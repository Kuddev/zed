use super::*;
use crate::{
    AtlasTextureId, AtlasTextureKind, AtlasTile, ContentMask, DevicePixels, Quad, TileId, size,
};

fn rect(x: f32) -> Bounds<ScaledPixels> {
    Bounds::new(
        point(ScaledPixels(x), ScaledPixels(4.)),
        size(ScaledPixels(12.), ScaledPixels(12.)),
    )
}

fn sprite(x: f32) -> MonochromeSprite {
    MonochromeSprite {
        order: 0,
        pad: 0,
        bounds: rect(x),
        content_mask: ContentMask { bounds: rect(x) },
        color: crate::white(),
        tile: AtlasTile {
            texture_id: AtlasTextureId {
                index: 1,
                kind: AtlasTextureKind::Monochrome,
            },
            tile_id: TileId(0),
            padding: 0,
            bounds: Default::default(),
        },
        transformation: TransformationMatrix::unit(),
    }
}

fn insert(scene: &mut Scene, sprite: MonochromeSprite) {
    scene.insert_primitive(sprite);
    let params = RenderSvgParams {
        path: "arc.svg".into(),
        size: size(DevicePixels(12), DevicePixels(12)),
    };
    scene.rotate_last_sprite(params, vec![255; 144].into(), 0.);
}

#[test]
fn retained_rotation_preserves_sorting_replay_clipping_and_ownership() {
    let mut scene = Scene::default();
    scene.insert_primitive(sprite(16.));
    insert(&mut scene, sprite(16.));
    insert(&mut scene, sprite(44.));
    scene.finish();
    assert!(scene.can_promote_rotations);
    scene.set_rotation_visibility(false);
    assert_eq!(scene.monochrome_sprites[0].color.a, 1.);
    assert_eq!(scene.monochrome_sprites[1].color.a, 0.);
    let mut replay = Scene::default();
    replay.replay(0..scene.len(), &scene);
    replay.finish();
    assert_eq!(replay.rotations.len(), 2);
    assert!(replay.can_promote_rotations);
    assert!(
        replay
            .monochrome_sprites
            .iter()
            .all(|sprite| sprite.color.a == 1.)
    );
    replay.update_rotations(0.25);
    assert_eq!(
        replay.monochrome_sprites[0].transformation,
        TransformationMatrix::unit()
    );
    for sprite in &replay.monochrome_sprites[1..] {
        let center = sprite.bounds.center().map(|v| crate::px(v.0));
        let rotated = sprite.transformation.apply(center);
        assert!((rotated.x.0 - center.x.0).abs() < 0.001);
        assert!((rotated.y.0 - center.y.0).abs() < 0.001);
        assert!(sprite.transformation.rotation_scale[1][0] > 0.999);
    }
    replay.clear();
    assert!(replay.rotations.is_empty());
    let mut clipped = sprite(16.);
    clipped.content_mask.bounds = rect(18.);
    insert(&mut replay, clipped);
    replay.finish();
    assert!(!replay.can_promote_rotations);
}

#[test]
fn a_later_overlay_or_transformed_sprite_keeps_the_arc_inline() {
    let mut scene = Scene::default();
    scene.push_layer(rect(16.));
    insert(&mut scene, sprite(16.));
    scene.insert_primitive(Quad {
        bounds: rect(18.),
        content_mask: ContentMask { bounds: rect(18.) },
        background: crate::white().into(),
        ..Default::default()
    });
    scene.pop_layer();
    scene.finish();
    assert!(!scene.can_promote_rotations);
    assert!(scene.monochrome_sprites[0].order < scene.quads[0].order);
    scene.clear();
    insert(&mut scene, sprite(16.));
    let mut moved = sprite(44.);
    moved.content_mask.bounds = rect(16.).union(&rect(44.));
    moved.transformation =
        TransformationMatrix::unit().translate(point(ScaledPixels(-28.), ScaledPixels(0.)));
    scene.insert_primitive(moved);
    scene.finish();
    assert!(!scene.can_promote_rotations);
}
