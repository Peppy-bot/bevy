//! Draws the shadow map of a point or spot light only in a frame that
//! changes it.
//!
//! The shadow maps of the point and spot lights are layers of two textures
//! that live from frame to frame, and a layer that no pass draws keeps its
//! depth. A view of such a light, one face of a point light's cube or the
//! map of a spot light, is thus drawn only in a frame where the picture it
//! holds is not the picture a draw would give. The casters of a view are
//! the meshes it shows that have a pipeline of the shadow pass
//! ([`SpecializedShadowMaterialPipelineCache`]): a mesh whose material
//! casts no shadow is none. A view is drawn when:
//!
//! * its layer or its projection changed ([`ShadowViewPicture`]): the light
//!   moved, its near plane, its cone or the size of the maps changed, or
//!   the texture that holds the maps was made again, which happens when
//!   the count of the lights that cast shadows changes;
//! * a caster entered or left the view, which the visible entities of the
//!   view tell;
//! * a caster of the view moved ([`MovedShadowCasters`]);
//! * the mesh or the material of a caster of the view changed, by handle or
//!   by content, or a mesh that the view shows became a caster
//!   ([`DirtySpecializations`], [`PendingShadowQueues`]);
//! * one of its casters is culled on the GPU alone (`NoCpuCulling`): what
//!   the GPU reads to cull it is in no list of a frame;
//! * its last draw left out a caster that the next draw can show: one that
//!   waits for its material or for its mesh instance
//!   ([`PendingShadowQueues`]), or it was no draw in full
//!   ([`HeldShadowView::note_draw`]). A mesh whose vertices are not on the
//!   GPU is no such caster: no draw shows it until they arrive, which makes
//!   it a caster.
//!
//! A view is a root view of the render graph through its
//! [`RootNonCameraView`]. [`choose_shadow_views_to_draw`] gives that marker
//! to each view that must be drawn and takes it from each other one, so a
//! view that holds its picture runs no pass at all: no shadow pass and no
//! mesh preprocessing.
//!
//! Nothing tells that a shader gives a caster another shape with no change
//! of its transform, of its mesh or of its material, as a vertex shader
//! that reads the time does. Such a caster carries
//! [`AnimatedShadowCaster`], and each view that shows it is drawn in each
//! frame.
//!
//! The shadow maps of a directional light are not held: its cascades follow
//! the camera.

use crate::*;
use bevy_core_pipeline::schedule::RootNonCameraView;
use bevy_ecs::{prelude::*, schedule::ScheduleLabel};
use bevy_math::{Mat4, UVec4};
use bevy_mesh::{morph::MeshMorphWeights, skinning::SkinnedMesh, Mesh3d, MeshTag};
use bevy_render::{
    batching::gpu_preprocessing::GpuPreprocessingSupport,
    camera::DirtySpecializations,
    mesh::RenderMesh,
    render_asset::RenderAssets,
    render_phase::{BinnedRenderPhase, ViewBinnedRenderPhases},
    render_resource::{CachedRenderPipelineId, PipelineCache, TextureId},
    sync_world::MainEntity,
    view::{ExtractedView, RenderShadowMapVisibleEntities},
    Extract,
};
use bevy_transform::components::GlobalTransform;
use core::sync::atomic::{AtomicBool, Ordering};

/// The layer of a shadow map texture that a view of a point or spot light
/// draws.
///
/// `prepare_lights` puts it on the view each time it makes or updates the
/// view.
#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
#[require(HeldShadowView)]
pub struct ShadowMapLayer {
    /// The texture that holds the shadow maps.
    pub texture: TextureId,
    /// The array layer of the view in that texture.
    pub layer: u32,
}

/// What fixes the picture of a view of a point or spot light, next to the
/// casters: the layer the view draws and its projection.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ShadowViewPicture {
    layer: ShadowMapLayer,
    world_from_view: Mat4,
    clip_from_view: Mat4,
    viewport: UVec4,
}

impl ShadowViewPicture {
    fn of(layer: ShadowMapLayer, view: &ExtractedView) -> Self {
        Self {
            layer,
            world_from_view: view.world_from_view.to_matrix(),
            clip_from_view: view.clip_from_view,
            viewport: view.viewport,
        }
    }
}

/// The picture that the layer of a view of a point or spot light holds.
#[derive(Component, Default, Debug)]
pub struct HeldShadowView {
    /// The picture of the last draw that [`choose_shadow_views_to_draw`]
    /// asked for, when no caster waited for that draw, and `None` before
    /// the first such draw.
    picture: Option<ShadowViewPicture>,
    /// Whether the pass of that draw drew each item of the view
    /// ([`Self::note_draw`]). The pass sets it, and reads the view only.
    drawn_in_full: AtomicBool,
}

impl HeldShadowView {
    /// Notes that a pass drew `phase` into the layer of the view with no
    /// error. The draw is in full when each item drew: an item draws
    /// nothing while its pipeline is not compiled, and, as `DrawMesh` tells,
    /// while the mesh preprocessing of the view did not run, for want of
    /// its bind groups or of its pipelines.
    pub(crate) fn note_draw(
        &self,
        phase: &BinnedRenderPhase<Shadow>,
        pipeline_cache: &PipelineCache,
        preprocess_pipelines: Option<&PreprocessPipelines>,
        preprocessing_support: &GpuPreprocessingSupport,
        has_preprocess_bind_groups: bool,
    ) {
        let instances_are_ready = preprocess_pipelines.is_none_or(|pipelines| {
            has_preprocess_bind_groups
                && pipelines.pipelines_are_loaded(pipeline_cache, preprocessing_support)
        });
        if instances_are_ready && pipelines_are_compiled(phase, pipeline_cache) {
            self.drawn_in_full.store(true, Ordering::Relaxed);
        }
    }

    /// Takes the picture from the view: the next frame draws it.
    fn release(&mut self) {
        self.picture = None;
    }
}

/// Marks a mesh whose cast shadow changes with no change of its transform,
/// of its mesh or of its material: one that a vertex shader moves with the
/// time. Each shadow view of a point or spot light that shows it is drawn
/// in each frame.
#[derive(Component, Clone, Copy, Default, Debug)]
pub struct AnimatedShadowCaster;

/// The meshes whose cast shadow can differ from the one of the frame
/// before with no change of a mesh or of a material: those whose transform
/// or tag changed, those that lost their tag, their skin or their morph
/// weights, and those that a skin or morph targets deform or that carry
/// [`AnimatedShadowCaster`], which count as changed in each frame.
///
/// The list is of one frame, in no order.
#[derive(Resource, Default, Debug)]
pub struct MovedShadowCasters(Vec<MainEntity>);

/// Lists the meshes of [`MovedShadowCasters`] for the frame.
pub fn extract_moved_shadow_casters(
    mut moved_casters: ResMut<MovedShadowCasters>,
    casters: Extract<
        Query<
            Entity,
            (
                With<Mesh3d>,
                Or<(
                    Changed<GlobalTransform>,
                    Changed<MeshTag>,
                    With<SkinnedMesh>,
                    With<MeshMorphWeights>,
                    With<AnimatedShadowCaster>,
                )>,
            ),
        >,
    >,
    (mut tags_removed, mut skins_removed, mut morph_weights_removed, mut animation_removed): (
        Extract<RemovedComponents<MeshTag>>,
        Extract<RemovedComponents<SkinnedMesh>>,
        Extract<RemovedComponents<MeshMorphWeights>>,
        Extract<RemovedComponents<AnimatedShadowCaster>>,
    ),
) {
    moved_casters.0.clear();
    moved_casters.0.extend(
        casters
            .iter()
            .chain(tags_removed.read())
            .chain(skins_removed.read())
            .chain(morph_weights_removed.read())
            .chain(animation_removed.read())
            .map(MainEntity::from),
    );
}

/// Takes the picture from each view of a point or spot light when a caster
/// of the view changed its mesh or its material, by handle or by content,
/// or lost one of them.
///
/// It runs before `specialize_shadows` takes the pipelines of these casters
/// away, so it reads the casters that the last draw of each view showed.
pub fn release_shadow_views_of_changed_casters(
    mut views: Query<(&ExtractedView, &mut HeldShadowView), With<ShadowMapLayer>>,
    shadow_pipelines: Res<SpecializedShadowMaterialPipelineCache>,
    dirty_specializations: Res<DirtySpecializations>,
) {
    if dirty_specializations.changed_renderables.is_empty()
        && dirty_specializations.removed_renderables.is_empty()
    {
        return;
    }
    for (view, mut held) in &mut views {
        let draws_a_changed_mesh = shadow_pipelines
            .get(&view.retained_view_entity)
            .is_some_and(|casters| {
                dirty_specializations
                    .iter_to_despecialize()
                    .any(|changed| casters.contains_key(changed))
            });
        if draws_a_changed_mesh {
            held.release();
        }
    }
}

/// Makes each view of a point or spot light whose layer does not hold the
/// picture of the frame a root view of the render graph, and takes each
/// other one out of the graph (see the module documentation).
///
/// A view whose draw of this frame leaves out a caster stays in the graph
/// until a draw is in full.
pub fn choose_shadow_views_to_draw(
    mut commands: Commands,
    mut views: Query<(
        Entity,
        &LightEntity,
        &ExtractedView,
        &ShadowMapLayer,
        &mut HeldShadowView,
        Has<RootNonCameraView>,
    )>,
    shadow_map_visible_entities: Query<&RenderShadowMapVisibleEntities>,
    shadow_render_phases: Res<ViewBinnedRenderPhases<Shadow>>,
    shadow_pipelines: Res<SpecializedShadowMaterialPipelineCache>,
    pending_shadow_queues: Res<PendingShadowQueues>,
    render_mesh_instances: Res<RenderMeshInstances>,
    render_meshes: Res<RenderAssets<RenderMesh>>,
    dirty_specializations: Res<DirtySpecializations>,
    moved_casters: Res<MovedShadowCasters>,
    mut changed_meshes: Local<Vec<MainEntity>>,
) {
    changed_meshes.clear();
    changed_meshes.extend(
        moved_casters
            .0
            .iter()
            .chain(&dirty_specializations.changed_renderables),
    );
    changed_meshes.sort_unstable();
    changed_meshes.dedup();

    let has_no_vertices = |mesh: &MainEntity| {
        render_mesh_instances
            .render_mesh_queue_data(*mesh)
            .is_some_and(|instance| render_meshes.get(instance.mesh_asset_id()).is_none())
    };

    for (view_entity, light_entity, view, layer, mut held, is_root_view) in &mut views {
        let retained_view_entity = view.retained_view_entity;

        // A light that the frame does not light the scene with has no
        // phase: no pass can draw its view, and its layer can go to
        // another light, so the view holds no picture.
        if !shadow_render_phases.contains_key(&retained_view_entity) {
            held.release();
            if is_root_view {
                commands.entity(view_entity).remove::<RootNonCameraView>();
            }
            continue;
        }

        let picture = ShadowViewPicture::of(*layer, view);
        let casters = shadow_pipelines.get(&retained_view_entity);
        let is_caster =
            |mesh: &MainEntity| casters.is_some_and(|casters| casters.contains_key(mesh));
        let casters_changed =
            get_shadow_map_visible_entities(&shadow_map_visible_entities, light_entity, view)
                .get::<Mesh3d>()
                .is_some_and(|shown| {
                    shown
                        .added_entities
                        .iter()
                        .chain(&shown.removed_entities)
                        .any(|(_, mesh)| is_caster(mesh))
                        || shown.entities_gpu_culling.keys().any(is_caster)
                        || shows_any_caster(&shown.entities_cpu_culling, &changed_meshes, is_caster)
                });
        let pending = pending_shadow_queues.get(&retained_view_entity);
        // The draw of this frame leaves out no caster that waits.
        let no_caster_waits = pending.is_none_or(|pending| {
            pending
                .current_frame
                .iter()
                .all(|(_, mesh)| has_no_vertices(mesh))
        });
        let a_pending_mesh_became_a_caster = pending
            .is_some_and(|pending| pending.prev_frame.iter().any(|(_, mesh)| is_caster(mesh)));
        let holds_picture = held.picture == Some(picture)
            && *held.drawn_in_full.get_mut()
            && !casters_changed
            && !a_pending_mesh_became_a_caster
            && !dirty_specializations.must_wipe_specializations_for_view(retained_view_entity)
            && no_caster_waits;

        if holds_picture {
            if is_root_view {
                commands.entity(view_entity).remove::<RootNonCameraView>();
            }
            continue;
        }

        held.picture = no_caster_waits.then_some(picture);
        *held.drawn_in_full.get_mut() = false;
        if !is_root_view {
            commands
                .entity(view_entity)
                .insert(RootNonCameraView(Core3d.intern()));
        }
    }
}

/// True when a view that shows the meshes `shown` shows one of `changed`
/// that is a caster. Both lists are sorted by main entity.
fn shows_any_caster(
    shown: &[(Entity, MainEntity)],
    changed: &[MainEntity],
    is_caster: impl Fn(&MainEntity) -> bool,
) -> bool {
    // Search the longer list for each entity of the shorter one.
    if changed.len() <= shown.len() {
        changed.iter().any(|mesh| {
            shown
                .binary_search_by_key(mesh, |(_, shown)| *shown)
                .is_ok()
                && is_caster(mesh)
        })
    } else {
        shown
            .iter()
            .any(|(_, mesh)| changed.binary_search(mesh).is_ok() && is_caster(mesh))
    }
}

/// True when each pipeline that the items of `phase` draw with is compiled.
/// An item whose pipeline is not compiled draws nothing.
fn pipelines_are_compiled(
    phase: &BinnedRenderPhase<Shadow>,
    pipeline_cache: &PipelineCache,
) -> bool {
    let is_compiled =
        |pipeline: CachedRenderPipelineId| pipeline_cache.get_render_pipeline(pipeline).is_some();

    phase
        .multidrawable_meshes
        .keys()
        .all(|batch_set_key| is_compiled(batch_set_key.pipeline))
        && phase
            .batchable_meshes
            .keys()
            .all(|(batch_set_key, _)| is_compiled(batch_set_key.pipeline))
        && phase
            .unbatchable_meshes
            .keys()
            .all(|(batch_set_key, _)| is_compiled(batch_set_key.pipeline))
        && phase
            .non_mesh_items
            .keys()
            .all(|(batch_set_key, _)| is_compiled(batch_set_key.pipeline))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn main_entity(index: u32) -> MainEntity {
        MainEntity::from(Entity::from_raw_u32(index).unwrap())
    }

    /// The meshes of `indices`, sorted as the lists of a frame are: the
    /// order of the entities is not the order of their indices.
    fn meshes(indices: &[u32]) -> Vec<MainEntity> {
        let mut meshes: Vec<MainEntity> = indices.iter().copied().map(main_entity).collect();
        meshes.sort_unstable();
        meshes
    }

    /// Whether a view that shows the meshes `shown` shows one of the meshes
    /// `changed` among the casters `casters`.
    fn shows_any(shown: &[u32], changed: &[u32], casters: &[u32]) -> bool {
        let shown: Vec<(Entity, MainEntity)> = meshes(shown)
            .into_iter()
            .map(|mesh| (Entity::PLACEHOLDER, mesh))
            .collect();
        let casters = meshes(casters);
        shows_any_caster(&shown, &meshes(changed), |mesh| casters.contains(mesh))
    }

    #[test]
    fn a_view_shows_a_changed_caster_of_its_list() {
        let shown = [2, 5, 8, 11];
        // Fewer changed meshes than the view shows, and more.
        assert!(shows_any(&shown, &[1, 8], &shown));
        assert!(shows_any(&shown, &[1, 3, 4, 5, 6, 7], &shown));
        assert!(!shows_any(&shown, &[1, 9], &shown));
        assert!(!shows_any(&shown, &[0, 1, 3, 4, 6, 7, 9, 10], &shown));
    }

    #[test]
    fn a_changed_mesh_that_casts_no_shadow_changes_no_view() {
        let shown = [2, 5, 8, 11];
        assert!(!shows_any(&shown, &[5], &[2, 8, 11]));
        assert!(!shows_any(&shown, &[1, 2, 3, 4, 5, 6, 7, 8], &[11]));
        assert!(shows_any(&shown, &[5, 8], &[8]));
    }

    #[test]
    fn a_view_shows_no_changed_caster_when_none_changed_or_it_shows_none() {
        assert!(!shows_any(&[2, 5], &[], &[2, 5]));
        assert!(!shows_any(&[], &[2, 5], &[2, 5]));
    }
}
