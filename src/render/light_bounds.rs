//! Keeps the light of a point or spot light that casts no shadow map inside
//! a box.
//!
//! Without a shadow map nothing stops the direct light of such a light: it
//! goes through a wall and lights the room behind it. The box says how far
//! the light may go, for example over the room that the light hangs in.

use bevy_ecs::component::Component;
use bevy_math::Vec3;

/// The box, along the axes of the world, that holds the light of a
/// [`PointLight`](bevy_light::PointLight) or of a
/// [`SpotLight`](bevy_light::SpotLight) while it casts no shadow map. A
/// fragment outside the box takes no direct light from it. The light that a
/// surface transmits is tested at the point where it enters the surface.
///
/// The rendered position of a fragment is rounded, so a surface that lies on
/// a face of the box can fall on either side of it from one pixel to the
/// next. Keep the faces of the box off the surfaces of the scene.
///
/// A light that casts a shadow map goes where the map lets it: its box
/// changes nothing. A light without this component is unbounded, as one with
/// its default is. To take the bounds from a light, write the default: the
/// renderer reads the component when it changes, not when it is removed.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct UnshadowedLightBounds {
    /// The corner of the box with the lowest coordinates.
    pub min: Vec3,
    /// The corner of the box with the highest coordinates.
    pub max: Vec3,
}

impl UnshadowedLightBounds {
    /// The bounds that hold every point.
    pub const EVERYWHERE: Self = Self {
        min: Vec3::MIN,
        max: Vec3::MAX,
    };
}

impl Default for UnshadowedLightBounds {
    fn default() -> Self {
        Self::EVERYWHERE
    }
}
