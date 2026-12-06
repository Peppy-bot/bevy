import package::light_probe::{light_probe_iterator_new, light_probe_iterator_next};
import package::render::mesh_view_bindings as bindings;
import package::render::mesh_view_bindings::light_probes;
import package::render::mesh_view_types::{
    LIGHT_PROBE_FLAG_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE, LIGHT_PROBE_FLAG_PARALLAX_CORRECT
};
import package::render::pbr_lighting::{F_Schlick_vec, LightingInput, LayerLightingInput, LAYER_BASE, LAYER_CLEARCOAT};
import package::render::clustered_forward::ClusterableObjectIndexRanges;
import bevy_render::maths::quat_rotate;
@if(IRRADIANCE_VOLUME) import package::light_probe::irradiance_volume::irradiance_volume_light_for_reflection;

/// The maximum representable value in a 32-bit floating point number.
const FLOAT_MAX: f32 = 3.40282347e+38;

struct EnvironmentMapLight {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
};

struct EnvironmentMapRadiances {
    irradiance: vec3<f32>,
    radiance: vec3<f32>,
}

struct MultiscatterResult {
    FssEss: vec3<f32>,
    FmsEms: vec3<f32>,
    Edss: vec3<f32>,
}

/// Computes the direction at which to sample the reflection probe.
///
/// * `light_from_world` is the matrix that transforms world space into light
///   probe space (a 1×1×1 cube centered on the origin).
///
/// * `parallax_correction_bounds` is the half-extents of the simulated
///   reflection boundaries used for parallax correction, in light probe space.
///   It's ignored if the `parallax_correct` parameter is false.
///
/// * `parallax_correct` is true if parallax correction is to be applied and
///   false otherwise.
fn compute_cubemap_sample_dir(
    world_ray_origin: vec3<f32>,
    world_ray_direction: vec3<f32>,
    light_from_world: mat4x4<f32>,
    parallax_correction_bounds: vec3<f32>,
    parallax_correct: bool,
    view_rotation: vec4<f32>,
) -> vec3<f32> {
    var sample_dir: vec3<f32>;

    // If we're supposed to parallax correct, then intersect with the light cube.
    if (parallax_correct) {
        // Compute the direction of the ray bouncing off the surface, in light
        // probe space.
        // Recall that light probe space is a 1×1×1 cube centered at the origin.
        let ray_origin = (light_from_world * vec4(world_ray_origin, 1.0)).xyz;
        let ray_direction = (light_from_world * vec4(world_ray_direction, 0.0)).xyz;

        // Solve for the intersection of that ray with each side of the cube.
        // Since our light probe is a 1×1×1 cube centered at the origin in light
        // probe space, the faces of the cube are at X = ±0.5, Y = ±0.5, and Z =
        // ±0.5.
        var t0 = (-parallax_correction_bounds - ray_origin) / ray_direction;
        var t1 = (parallax_correction_bounds - ray_origin) / ray_direction;

        // We're shooting the rays forward, so we need to rule out negative time
        // values. So, if t is negative, make it a large value so that we won't
        // choose it below.
        // We would use infinity here but WGSL forbids it:
        // https://github.com/gfx-rs/wgpu/issues/5515
        t0 = select(vec3(FLOAT_MAX), t0, t0 >= vec3(0.0));
        t1 = select(vec3(FLOAT_MAX), t1, t1 >= vec3(0.0));

        // Choose the minimum valid time value to find the intersection of the
        // first cube face.
        let t_min = min(t0, t1);
        let t = min(min(t_min.x, t_min.y), t_min.z);

        // Compute the sample direction. (It doesn't have to be normalized.)
        sample_dir = ray_origin + ray_direction * t;
    } else {
        // We treat the reflection as infinitely far away in the non-parallax
        // case, so the ray origin is irrelevant.
        sample_dir = (light_from_world * vec4(world_ray_direction, 0.0)).xyz;
    }

    // Rotating the world space ray direction by the environment map light view rotation,
    // it is equivalent to rotating the environment cubemap itself.
    sample_dir = quat_rotate(view_rotation, sample_dir);

    // Cubemaps are left-handed, so we negate the Z coordinate.
    sample_dir.z = -sample_dir.z;
    return sample_dir;
}

// Define two versions of this function, one for the case in which there are
// multiple light probes and one for the case in which only the view light probe
// is present.
//
// Without arrays of maps, only one diffuse and one specular cubemap bind to a
// view:
// - When the view carries its own environment map (`view_cubemap_index >= 0`),
//   it holds that map. Inside a reflection probe that an irradiance volume
//   holds, the volume's light replaces the view's map for reflections.
// - When the view carries no environment map (`view_cubemap_index < 0`), the
//   single bound slot holds the first reflection probe's cubemap
//   (`texture_index == 0`). Fragments inside that probe sample its prefiltered
//   specular and diffuse cubemaps directly, while fragments outside it take
//   their diffuse and specular light from the analytical sky fallback in
//   `light_probes` (`fallback_sky_irradiance.w != 0.0`).

@if(MULTIPLE_LIGHT_PROBES_IN_ARRAY)

fn compute_radiances(
    input: LayerLightingInput,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
    world_position: vec3<f32>,
    found_diffuse_indirect: bool,
) -> EnvironmentMapRadiances {
    // Unpack.
    let N = input.N;
    let R = input.R;
    let perceptual_roughness = input.perceptual_roughness;
    let roughness = input.roughness;

    var radiances: EnvironmentMapRadiances;

    // Find all reflection probes that contain the fragment. We're going to
    // accumulate all the radiance and irradiance from them in a weighted sum.
    var iterator = light_probe_iterator_new(
        world_position,
        /*is_irradiance_volume=*/ false,
        clusterable_object_index_ranges,
    );

    var total_weight = 0.0;
    radiances.irradiance = vec3(0.0);
    radiances.radiance = vec3(0.0);

    while (true) {
        var query_result = light_probe_iterator_next(&iterator);
        var view_rotation = vec4<f32>(0.0, 0.0, 0.0, 1.0);

        // If we reached the end of the light probe list, and we didn't find
        // enough reflection probes to reach a weight of 1.0, use the view
        // environment map if applicable. This allows for e.g. nice transitions
        // between the interior of a building and the outdoor environment map.
        if (query_result.texture_index < 0 && total_weight < 0.9999) {
            query_result.texture_index = light_probes.view_cubemap_index;
            query_result.intensity = light_probes.intensity_for_view;
            view_rotation = light_probes.view_rotation;
            query_result.light_from_world = mat4x4(
                vec4(1.0, 0.0, 0.0, 0.0),
                vec4(0.0, 1.0, 0.0, 0.0),
                vec4(0.0, 0.0, 1.0, 0.0),
                vec4(0.0, 0.0, 0.0, 1.0)
            );
            query_result.parallax_correction_bounds = vec3(0.0);
            if light_probes.view_environment_map_affects_lightmapped_mesh_diffuse != 0u {
                query_result.flags = LIGHT_PROBE_FLAG_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE;
            } else {
                query_result.flags = 0u;
            }
            query_result.weight = 1.0 - total_weight;
        }

        // If we reached the end, we're done.
        if (query_result.texture_index < 0) {
            break;
        }

        // Split-sum approximation for image based lighting: https://cdn2.unrealengine.com/Resources/files/2013SiggraphPresentationsNotes-26915738.pdf
        let radiance_level = perceptual_roughness * f32(textureNumLevels(
            bindings::specular_environment_maps[query_result.texture_index]) - 1u);

        // If we're lightmapped, and we shouldn't accumulate diffuse light from the
        // environment map, note that.
        var enable_diffuse = !found_diffuse_indirect;
        @if(LIGHTMAP)
        enable_diffuse = enable_diffuse &&
            (query_result.flags & LIGHT_PROBE_FLAG_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE) != 0u;

        let parallax_correct = (query_result.flags & LIGHT_PROBE_FLAG_PARALLAX_CORRECT) != 0u;

        if (enable_diffuse) {
            let irradiance_sample_dir = compute_cubemap_sample_dir(
                world_position,
                N,
                query_result.light_from_world,
                query_result.parallax_correction_bounds,
                parallax_correct,
                view_rotation,
            );
            radiances.irradiance += textureSampleLevel(
                bindings::diffuse_environment_maps[query_result.texture_index],
                bindings::environment_map_sampler,
                irradiance_sample_dir,
                0.0).rgb * query_result.intensity * query_result.weight;
        }

        var radiance_sample_dir = radiance_sample_direction(N, R, roughness);
        radiance_sample_dir = compute_cubemap_sample_dir(
            world_position,
            radiance_sample_dir,
            query_result.light_from_world,
            query_result.parallax_correction_bounds,
            parallax_correct,
            view_rotation,
        );
        radiances.radiance +=
            textureSampleLevel(
                bindings::specular_environment_maps[query_result.texture_index],
                bindings::environment_map_sampler,
                radiance_sample_dir,
                radiance_level).rgb * query_result.intensity * query_result.weight;

        total_weight += query_result.weight;
    }

    if (total_weight != 0.0) {
        radiances.irradiance /= total_weight;
        radiances.radiance /= total_weight;
    }

    return radiances;
}

@else   // MULTIPLE_LIGHT_PROBES_IN_ARRAY

fn compute_radiances(
    input: LayerLightingInput,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
    world_position: vec3<f32>,
    found_diffuse_indirect: bool,
) -> EnvironmentMapRadiances {
    // Unpack.
    let N = input.N;
    let R = input.R;
    let perceptual_roughness = input.perceptual_roughness;
    let roughness = input.roughness;

    var radiances: EnvironmentMapRadiances;
    radiances.irradiance = vec3(0.0);
    radiances.radiance = vec3(0.0);

    // Split-sum approximation for image based lighting: https://cdn2.unrealengine.com/Resources/files/2013SiggraphPresentationsNotes-26915738.pdf
    // Technically we could use textureNumLevels(specular_environment_map) - 1 here, but we use a uniform
    // because textureNumLevels() does not work on WebGL2
    let radiance_level = perceptual_roughness * f32(light_probes.smallest_specular_mip_level_for_view);
    let radiance_dir = radiance_sample_direction(N, R, roughness);

    if (light_probes.view_cubemap_index < 0) {
        let probe = bound_reflection_probe(world_position, clusterable_object_index_ranges);
        if (probe.weight > 0.0) {
            var enable_probe_diffuse = !found_diffuse_indirect;
            @if(LIGHTMAP)
            enable_probe_diffuse = enable_probe_diffuse &&
                (probe.flags & LIGHT_PROBE_FLAG_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE) != 0u;
            if (enable_probe_diffuse) {
                var irradiance_sample_dir = quat_rotate(light_probes.view_rotation, N);
                irradiance_sample_dir.z = -irradiance_sample_dir.z;
                radiances.irradiance += textureSampleLevel(
                    bindings::diffuse_environment_map,
                    bindings::environment_map_sampler,
                    irradiance_sample_dir,
                    0.0).rgb * probe.intensity * probe.weight;
            }
            var radiance_sample_dir = quat_rotate(light_probes.view_rotation, radiance_dir);
            radiance_sample_dir.z = -radiance_sample_dir.z;
            radiances.radiance += textureSampleLevel(
                bindings::specular_environment_map,
                bindings::environment_map_sampler,
                radiance_sample_dir,
                radiance_level).rgb * probe.intensity * probe.weight;
        }
        let outdoor_weight = 1.0 - probe.weight;
        if (outdoor_weight > 0.0) {
            var enable_fallback_diffuse = !found_diffuse_indirect;
            @if(LIGHTMAP)
            enable_fallback_diffuse = enable_fallback_diffuse &&
                light_probes.view_environment_map_affects_lightmapped_mesh_diffuse != 0u;
            if (enable_fallback_diffuse) {
                radiances.irradiance += sky_fallback_irradiance(N) * outdoor_weight;
            }
            radiances.radiance += sky_fallback_radiance(radiance_dir, perceptual_roughness) * outdoor_weight;
        }
        return radiances;
    }

    let intensity = light_probes.intensity_for_view;

    // If we're lightmapped, and we shouldn't accumulate diffuse light from the
    // environment map, note that.
    var enable_diffuse = !found_diffuse_indirect;
    @if(LIGHTMAP)
    enable_diffuse = enable_diffuse &&
        light_probes.view_environment_map_affects_lightmapped_mesh_diffuse != 0u;

    if (enable_diffuse) {
        var irradiance_sample_dir = N;
        // Rotating the world space ray direction by the environment map light view rotation,
        // it is equivalent to rotating the environment cubemap itself.
        irradiance_sample_dir = quat_rotate(light_probes.view_rotation, irradiance_sample_dir);
        // Cube maps are left-handed so we negate the z coordinate.
        irradiance_sample_dir.z = -irradiance_sample_dir.z;
        radiances.irradiance = textureSampleLevel(
            bindings::diffuse_environment_map,
            bindings::environment_map_sampler,
            irradiance_sample_dir,
            0.0).rgb * intensity;
    }

    var radiance_sample_dir = radiance_dir;
    // Rotating the world space ray direction by the environment map light view rotation,
    // it is equivalent to rotating the environment cubemap itself.
    radiance_sample_dir = quat_rotate(light_probes.view_rotation, radiance_sample_dir);
    // Cube maps are left-handed so we negate the z coordinate.
    radiance_sample_dir.z = -radiance_sample_dir.z;
    radiances.radiance = textureSampleLevel(
        bindings::specular_environment_map,
        bindings::environment_map_sampler,
        radiance_sample_dir,
        radiance_level).rgb * intensity;

    @if(IRRADIANCE_VOLUME) {
        let probe_weight = reflection_probe_weight(world_position, clusterable_object_index_ranges);
        if (probe_weight > 0.0) {
            let volume = irradiance_volume_light_for_reflection(
                world_position,
                radiance_dir,
                clusterable_object_index_ranges,
            );
            if (volume.found) {
                radiances.radiance = mix(radiances.radiance, volume.irradiance, probe_weight);
            }
        }
    }

    return radiances;
}

@if(STANDARD_MATERIAL_CLEARCOAT)

/// Adds the environment map light from the clearcoat layer to that of the base
/// layer.
fn environment_map_light_clearcoat(
    out: ptr<function, EnvironmentMapLight>,
    input: ptr<function, LightingInput>,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
    found_diffuse_indirect: bool,
) {
    // Unpack.
    let world_position = (*input).P;
    let clearcoat_NdotV = (*input).layers[LAYER_CLEARCOAT].NdotV;
    let clearcoat_strength = (*input).clearcoat_strength;

    // Calculate the Fresnel term `Fc` for the clearcoat layer.
    // 0.04 is a hardcoded value for F0 from the Filament spec.
    let clearcoat_F0 = vec3<f32>(0.04);
    let Fc = F_Schlick_vec(clearcoat_F0, 1.0, clearcoat_NdotV) * clearcoat_strength;
    let inv_Fc = 1.0 - Fc;

    let clearcoat_radiances = compute_radiances(
        (*input).layers[LAYER_CLEARCOAT],
        clusterable_object_index_ranges,
        world_position,
        found_diffuse_indirect,
    );

    // Composite the clearcoat layer on top of the existing one.
    // These formulas are from Filament:
    // <https://google.github.io/filament/Filament.md.html#lighting/imagebasedlights/clearcoat>
    (*out).diffuse *= inv_Fc;
    (*out).specular = (*out).specular * inv_Fc * inv_Fc + clearcoat_radiances.radiance * Fc;
}

/// Multiscattering approximation: https://www.jcgt.org/published/0008/01/03/paper.pdf
///
/// We initially used this (https://bruop.github.io/ibl) reference with Roughness Dependent
/// Fresnel, but it made fresnel very bright so we reverted to the "typical" fresnel term.
fn compute_multiscatter(
    F0: vec3<f32>,
    F_ab: vec2<f32>,
    Ems: f32,
    specular_occlusion: f32,
) -> MultiscatterResult {
    let FssEss = (F0 * F_ab.x + F_ab.y) * specular_occlusion;
    let Favg = F0 + (1.0 - F0) / 21.0;
    let FmsEms = FssEss * Favg / (1.0 - Ems * Favg) * Ems;
    let Edss = 1.0 - (FssEss + FmsEms);

    return MultiscatterResult(FssEss, FmsEms, Edss);
}

fn environment_map_light(
    input: ptr<function, LightingInput>,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
    found_diffuse_indirect: bool,
) -> EnvironmentMapLight {
    // Unpack.
    let roughness = (*input).layers[LAYER_BASE].roughness;
    let diffuse_color = (*input).diffuse_color;
    let metallic = (*input).metallic;
    let NdotV = (*input).layers[LAYER_BASE].NdotV;
    let F_ab = (*input).F_ab;
    let F0_dielectric = (*input).F0_dielectric;
    let F0_metallic = (*input).F0_metallic;
    let world_position = (*input).P;

    var out: EnvironmentMapLight;

    let radiances = compute_radiances(
        (*input).layers[LAYER_BASE],
        clusterable_object_index_ranges,
        world_position,
        found_diffuse_indirect,
    );

    if (all(radiances.irradiance == vec3(0.0)) && all(radiances.radiance == vec3(0.0))) {
        out.diffuse = vec3(0.0);
        out.specular = vec3(0.0);
        return out;
    }

    // No real world material has specular values under 0.02, so we use this range as a
    // "pre-baked specular occlusion" that extinguishes the fresnel term, for artistic control.
    // See: https://google.github.io/filament/Filament.md.html#specularocclusion
    let F0_surface = mix(F0_dielectric, F0_metallic, metallic);
    let specular_occlusion = saturate(dot(F0_surface, vec3(50.0 * 0.33)));

    // Compute per-material (dielectric and metallic separately) then mix the results.
    // We can't use F0 directly as the multiscattering term is nonlinear.
    let Ems = 1.0 - (F_ab.x + F_ab.y);

    let ms_dielectric = compute_multiscatter(F0_dielectric, F_ab, Ems, specular_occlusion);
    let ms_metallic = compute_multiscatter(F0_metallic, F_ab, Ems, specular_occlusion);

    let FssEss = mix(ms_dielectric.FssEss, ms_metallic.FssEss, metallic);
    let FmsEms = mix(ms_dielectric.FmsEms, ms_metallic.FmsEms, metallic);
    let kD = diffuse_color * ms_dielectric.Edss;

    if (!found_diffuse_indirect) {
        out.diffuse = (FmsEms + kD) * radiances.irradiance;
    } else {
        out.diffuse = vec3(0.0);
    }

    out.specular = FssEss * radiances.radiance;

    @if(STANDARD_MATERIAL_CLEARCOAT)
    environment_map_light_clearcoat(
        &out,
        input,
        clusterable_object_index_ranges,
        found_diffuse_indirect,
    );

    return out;
}

/// "Moving Frostbite to Physically Based Rendering 3.0", listing 22
/// https://seblagarde.wordpress.com/wp-content/uploads/2015/07/course_notes_moving_frostbite_to_pbr_v32.pdf#page=70
fn radiance_sample_direction(N: vec3<f32>, R: vec3<f32>, roughness: f32) -> vec3<f32> {
    let smoothness = saturate(1.0 - roughness);
    let lerp_factor = smoothness * (sqrt(smoothness) + roughness);
    return mix(N, R, lerp_factor);
}

/// The diffuse light, along `direction` (a world direction), of the
/// environment maps that give the fragment at `world_position` its
/// reflection: the reflection probes that hold the fragment, weighted as
/// `compute_radiances` weighs them, the view environment map making up the
/// rest of the weight. The fragment's normal `N` plays no part: each map is
/// sampled along `direction`.
@if(MULTIPLE_LIGHT_PROBES_IN_ARRAY)
fn reflected_maps_irradiance(
    world_position: vec3<f32>,
    N: vec3<f32>,
    direction: vec3<f32>,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
) -> vec3<f32> {
    var iterator = light_probe_iterator_new(
        world_position,
        /*is_irradiance_volume=*/ false,
        clusterable_object_index_ranges,
    );
    var total_weight = 0.0;
    var irradiance = vec3(0.0);
    while (true) {
        var query_result = light_probe_iterator_next(&iterator);
        var view_rotation = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if (query_result.texture_index < 0 && total_weight < 0.9999) {
            query_result.texture_index = light_probes.view_cubemap_index;
            query_result.intensity = light_probes.intensity_for_view;
            view_rotation = light_probes.view_rotation;
            query_result.light_from_world = mat4x4(
                vec4(1.0, 0.0, 0.0, 0.0),
                vec4(0.0, 1.0, 0.0, 0.0),
                vec4(0.0, 0.0, 1.0, 0.0),
                vec4(0.0, 0.0, 0.0, 1.0)
            );
            query_result.parallax_correction_bounds = vec3(0.0);
            query_result.flags = 0u;
            query_result.weight = 1.0 - total_weight;
        }
        if (query_result.texture_index < 0) {
            break;
        }
        let sample_dir = compute_cubemap_sample_dir(
            world_position,
            direction,
            query_result.light_from_world,
            query_result.parallax_correction_bounds,
            (query_result.flags & LIGHT_PROBE_FLAG_PARALLAX_CORRECT) != 0u,
            view_rotation,
        );
        irradiance += textureSampleLevel(
            bindings::diffuse_environment_maps[query_result.texture_index],
            bindings::environment_map_sampler,
            sample_dir,
            0.0).rgb * query_result.intensity * query_result.weight;
        total_weight += query_result.weight;
    }
    if (total_weight != 0.0) {
        irradiance /= total_weight;
    }
    return irradiance;
}

@else   // MULTIPLE_LIGHT_PROBES_IN_ARRAY
// The diffuse light of what gives the fragment at `world_position` its
// reflection without arrays of maps: when a view environment map is bound, it
// samples that map (and inside a reflection probe that an irradiance volume
// holds, the volume's along `N`); when no view environment map is bound, it
// samples the bound reflection probe's diffuse map inside the probe and the
// analytical sky fallback outside it.
fn reflected_maps_irradiance(
    world_position: vec3<f32>,
    N: vec3<f32>,
    direction: vec3<f32>,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
) -> vec3<f32> {
    var irradiance = vec3(0.0);
    if (light_probes.view_cubemap_index < 0) {
        let probe = bound_reflection_probe(world_position, clusterable_object_index_ranges);
        if (probe.weight > 0.0) {
            var sample_dir = quat_rotate(light_probes.view_rotation, direction);
            sample_dir.z = -sample_dir.z;
            irradiance += textureSampleLevel(
                bindings::diffuse_environment_map,
                bindings::environment_map_sampler,
                sample_dir,
                0.0).rgb * probe.intensity * probe.weight;
        }
        if (probe.weight < 1.0) {
            irradiance += sky_fallback_irradiance(direction) * (1.0 - probe.weight);
        }
        return irradiance;
    }
    // Rotating the world space ray direction by the environment map light view rotation,
    // it is equivalent to rotating the environment cubemap itself.
    var sample_dir = quat_rotate(light_probes.view_rotation, direction);
    // Cube maps are left-handed so we negate the z coordinate.
    sample_dir.z = -sample_dir.z;
    irradiance = textureSampleLevel(
        bindings::diffuse_environment_map,
        bindings::environment_map_sampler,
        sample_dir,
        0.0).rgb * light_probes.intensity_for_view;
    @if(IRRADIANCE_VOLUME) {
        let probe_weight = reflection_probe_weight(world_position, clusterable_object_index_ranges);
        if (probe_weight > 0.0) {
            let volume = irradiance_volume_light_for_reflection(
                world_position,
                N,
                clusterable_object_index_ranges,
            );
            if (volume.found) {
                irradiance = mix(irradiance, volume.irradiance, probe_weight);
            }
        }
    }
    return irradiance;
}

/// Unit direction of `direction`, falling back to `light_probes.fallback_up`
/// for a zero vector so normalization never yields NaN.
fn safe_fallback_dir(direction: vec3<f32>) -> vec3<f32> {
    let len = length(direction);
    return select(light_probes.fallback_up.xyz, direction / len, len > 1e-6);
}

/// Analytical sky diffuse irradiance along `direction` from `light_probes`'s
/// sky fallback.
fn sky_fallback_irradiance(direction: vec3<f32>) -> vec3<f32> {
    if (light_probes.fallback_sky_irradiance.w == 0.0) {
        return vec3(0.0);
    }
    let up = saturate(0.5 + 0.5 * dot(safe_fallback_dir(direction), light_probes.fallback_up.xyz));
    return mix(
        light_probes.fallback_ground_radiance.rgb,
        light_probes.fallback_sky_irradiance.rgb,
        up,
    );
}

/// Analytical sky radiance along `direction` from `light_probes`'s sky
/// fallback, softened toward the hemisphere irradiance with roughness.
fn sky_fallback_radiance(direction: vec3<f32>, perceptual_roughness: f32) -> vec3<f32> {
    if (light_probes.fallback_sky_irradiance.w == 0.0) {
        return vec3(0.0);
    }
    let dir = safe_fallback_dir(direction);
    let elevation = dot(dir, light_probes.fallback_up.xyz);
    let sharp = select(
        mix(
            light_probes.fallback_horizon_radiance.rgb,
            light_probes.fallback_ground_radiance.rgb,
            saturate(-elevation * 4.0),
        ),
        mix(
            light_probes.fallback_horizon_radiance.rgb,
            light_probes.fallback_sky_irradiance.rgb,
            sqrt(saturate(elevation)),
        ),
        elevation >= 0.0,
    );
    return mix(sharp, sky_fallback_irradiance(dir), perceptual_roughness * perceptual_roughness);
}

/// The reflection probe bound at slot 0 (`texture_index == 0`) at
/// `world_position` when no view environment map is attached.
struct BoundReflectionProbe {
    weight: f32,
    intensity: f32,
    flags: u32,
};

fn bound_reflection_probe(
    world_position: vec3<f32>,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
) -> BoundReflectionProbe {
    var iterator = light_probe_iterator_new(
        world_position,
        /*is_irradiance_volume=*/ false,
        clusterable_object_index_ranges,
    );
    var out = BoundReflectionProbe(0.0, 0.0, 0u);
    while (out.weight < 1.0) {
        let query_result = light_probe_iterator_next(&iterator);
        if (query_result.texture_index < 0) {
            break;
        }
        if (query_result.texture_index == 0) {
            out.weight += query_result.weight;
            out.intensity = query_result.intensity;
            out.flags = query_result.flags;
        }
    }
    out.weight = min(out.weight, 1.0);
    return out;
}

/// The weight of the reflection probes that contain the fragment at
/// `world_position`, up to 1: the share of its reflection that they give.
fn reflection_probe_weight(
    world_position: vec3<f32>,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
) -> f32 {
    var iterator = light_probe_iterator_new(
        world_position,
        /*is_irradiance_volume=*/ false,
        clusterable_object_index_ranges,
    );
    var total_weight = 0.0;
    while (total_weight < 1.0) {
        let query_result = light_probe_iterator_next(&iterator);
        if (query_result.texture_index < 0) {
            break;
        }
        total_weight += query_result.weight;
    }
    return min(total_weight, 1.0);
}

/// The least share of the luminance of the maps' diffuse light that
/// `baked_reflection_scale` divides a channel of the baked light by: a
/// darker channel of the maps would multiply its reflection's noise.
const MIN_CHANNEL_SHARE: f32 = 0.05;

/// The scale, per channel, that brings the environment maps' reflection on
/// the fragment at `world_position` to the level and the colour of the baked
/// light that reaches it.
///
/// `baked_irradiance` is the light that a lightmap or an irradiance volume
/// gives the fragment along its normal `N`, in the units of the maps'
/// diffuse light. The scale of each channel is that channel of the baked
/// light over the same channel of the diffuse light of the maps that give
/// the fragment its reflection (the reflection probes that hold it, then
/// the view environment map, `reflected_maps_irradiance`) along the
/// direction that the reflection samples (`radiance_sample_direction` of
/// `N`, the reflected view direction `R` and `roughness`; without arrays of
/// maps, an irradiance volume inside a reflection probe along `N`), or over
/// `MIN_CHANNEL_SHARE` of that light's luminance where the channel is
/// darker. The scaled reflection is the baked light times the maps'
/// reflection over the maps' diffuse light along one direction: it keeps
/// the detail of the maps at the level and in the colour of the baked
/// light, and a rough surface reflects about its baked light. The colour of
/// a map, a photograph of another room or the sky that gives a room its
/// reflections where no probe holds the fragment, does not show. Along `N`
/// in the place of that direction, a glossy surface seen at a grazing angle
/// would multiply a bright part of a map by a scale that a dark side of the
/// map gave.
///
/// The scale is 1 where no map reflects, and where the maps give no diffuse
/// light along that direction.
fn baked_reflection_scale(
    baked_irradiance: vec3<f32>,
    N: vec3<f32>,
    R: vec3<f32>,
    roughness: f32,
    world_position: vec3<f32>,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
) -> vec3<f32> {
    let environment_irradiance = reflected_maps_irradiance(
        world_position,
        N,
        radiance_sample_direction(N, R, roughness),
        clusterable_object_index_ranges,
    );
    // Rec. 709 luminance.
    let environment = dot(environment_irradiance, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (environment <= 0.0) {
        return vec3(1.0);
    }
    return baked_irradiance / max(environment_irradiance, vec3(MIN_CHANNEL_SHARE * environment));
}
