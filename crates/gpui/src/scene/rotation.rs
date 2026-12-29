use super::{MonochromeSprite, PaintOperation, Primitive, Scene, TransformationMatrix};
use crate::{Bounds, DrawOrder, Hsla, RenderSvgParams, ScaledPixels, point, radians};
use std::sync::Arc;

#[cfg(test)]
mod tests;

/// A circular monochrome SVG rotating clockwise once a second in device space.
/// Platforms can retain the mask and animate independently of window redraws.
#[derive(Clone)]
pub struct RotatingSvg {
    /// Device-pixel destination, always square.
    pub bounds: Bounds<ScaledPixels>,
    /// Source tint including the element's opacity.
    pub color: Hsla,
    /// Row-major coverage at the physical size of the destination.
    pub mask: Arc<[u8]>,
    /// Initial rotation in turns. Subsequent paints must not restart the animation.
    pub phase: f32,
    params: RenderSvgParams,
    order: DrawOrder,
    sprite: usize,
    operation: usize,
}

impl Scene {
    pub(crate) fn rotation_mask(&self, params: &RenderSvgParams) -> Option<Arc<[u8]>> {
        self.rotations
            .iter()
            .find(|item| &item.params == params)
            .map(|item| item.mask.clone())
    }

    pub(crate) fn rotate_last_sprite(
        &mut self,
        params: RenderSvgParams,
        mask: Arc<[u8]>,
        phase: f32,
    ) {
        let Some(sprite) = self.monochrome_sprites.last_mut() else {
            return;
        };
        // Make this a real paint-order boundary, even in an explicit layer.
        // No earlier batch can cover an arc promoted above the swap chain,
        // and replay reconstructs the boundary rather than reusing a frame index.
        sprite.order = self.maximum_order.saturating_add(1);
        self.maximum_order = sprite.order;
        self.order_offset = sprite.order.saturating_add(1);
        self.rotations.push(RotatingSvg {
            bounds: sprite.bounds,
            color: sprite.color,
            mask,
            phase,
            params,
            order: sprite.order,
            sprite: self.monochrome_sprites.len() - 1,
            operation: self.paint_operations.len(),
        });
        self.paint_operations
            .push(PaintOperation::Rotation(self.rotations.len() - 1));
    }

    pub(super) fn replay_rotation(&mut self, previous: &Scene, index: usize) {
        if let Some(rotation) = previous.rotations.get(index) {
            self.rotate_last_sprite(
                rotation.params.clone(),
                rotation.mask.clone(),
                rotation.phase,
            );
        }
    }

    pub(super) fn sort_monochrome_sprites(&mut self) {
        self.monochrome_sprites
            .sort_by_key(|sprite| (sprite.order, sprite.tile.tile_id));
        for rotation in &mut self.rotations {
            // The barrier makes the order unique; the GPU layout and alignment
            // padding are unchanged. Resolve once, not on every animation tick.
            rotation.sprite = self
                .monochrome_sprites
                .partition_point(|s| s.order < rotation.order);
        }
        // A native visual is above the swap chain. Never let it cover a later
        // menu, tooltip, shadow or effect, or escape a scroll viewport.
        self.can_promote_rotations = !self.rotations.is_empty()
            && self.rotations.iter().all(|rotation| {
                let sprite = &self.monochrome_sprites[rotation.sprite];
                let bounds = &rotation.bounds;
                bounds.intersect(&sprite.content_mask.bounds) == *bounds
                    && !self.paint_operations[rotation.operation + 1..]
                        .iter()
                        .any(|operation| {
                            let PaintOperation::Primitive(primitive) = operation else {
                                return false;
                            };
                            if !bounds.intersects(&primitive.content_mask().bounds) {
                                return false;
                            }
                            let coverage =
                                paint_bounds(primitive).intersect(&primitive.content_mask().bounds);
                            !coverage.is_empty() && bounds.intersects(&coverage)
                        })
            });
    }

    pub(crate) fn set_rotation_visibility(&mut self, visible: bool) {
        for rotation in &self.rotations {
            let sprite = &mut self.monochrome_sprites[rotation.sprite];
            sprite.color.a = if visible { rotation.color.a } else { 0. };
        }
    }

    pub(crate) fn update_rotations(&mut self, phase: f32) {
        for rotation in &self.rotations {
            let sprite = &mut self.monochrome_sprites[rotation.sprite];
            rotate(sprite, phase);
        }
    }
}

fn paint_bounds(primitive: &Primitive) -> Bounds<ScaledPixels> {
    let transform = match primitive {
        Primitive::Shadow(shadow) if shadow.inset != 0 => return shadow.element_bounds,
        // Match the Gaussian tail drawn by the native shadow shaders.
        Primitive::Shadow(shadow) => return shadow.bounds.dilate(shadow.blur_radius * 3.),
        Primitive::MonochromeSprite(sprite) => sprite.transformation,
        Primitive::SubpixelSprite(sprite) => sprite.transformation,
        _ => return *primitive.bounds(),
    };
    let bounds = primitive.bounds();
    if transform == TransformationMatrix::unit() {
        return *bounds;
    }
    let apply = |p: crate::Point<ScaledPixels>| {
        transform
            .apply(p.map(|v| crate::px(v.0)))
            .map(|v| ScaledPixels(v.0))
    };
    let mut min = apply(bounds.origin);
    let mut max = min;
    for corner in [
        bounds.top_right(),
        bounds.bottom_left(),
        bounds.bottom_right(),
    ] {
        let p = apply(corner);
        min = min.min(&p);
        max = max.max(&p);
    }
    Bounds::from_corners(min, max)
}

fn rotate(sprite: &mut MonochromeSprite, phase: f32) {
    let center = sprite.bounds.center();
    sprite.transformation = TransformationMatrix::unit()
        .translate(center)
        .rotate(radians(phase * std::f32::consts::TAU))
        .translate(point(center.x * -1., center.y * -1.));
}
