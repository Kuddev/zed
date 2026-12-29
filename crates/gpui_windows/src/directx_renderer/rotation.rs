use super::{DirectComposition, DirectXRenderer, RENDER_TARGET_FORMAT};
use anyhow::{Context, Result, ensure};
use gpui::RotatingSvg;
use std::sync::Arc;
use windows::{
    Win32::{
        Foundation::POINT,
        Graphics::{
            Direct3D11::{D3D11_BOX, ID3D11DeviceContext, ID3D11Texture2D},
            DirectComposition::{IDCompositionDevice, IDCompositionSurface, IDCompositionVisual},
            Dxgi::{Common::DXGI_ALPHA_MODE_PREMULTIPLIED, IDXGISurface},
        },
    },
    core::Interface,
};

#[derive(Default)]
pub(super) struct Layers {
    active: Vec<Layer>,
    disabled: bool,
}

struct Layer {
    image: RotatingSvg,
    visual: IDCompositionVisual,
}

impl DirectXRenderer {
    pub(crate) fn set_composited_rotations(&mut self, images: &[RotatingSvg]) -> bool {
        let (Some(composition), Some(devices)) = (&mut self.direct_composition, &self.devices)
        else {
            return false;
        };
        if self.skip_draws || composition.rotations.disabled {
            return false;
        }
        if let Err(error) = composition.sync_rotations(images, &devices.device_context) {
            log::warn!("Falling back to inline SVG rotation: {error:#}");
            // Even a failed multi-visual update may have queued removals/additions.
            // This root's only children are the rotating decorations. Its content
            // (the swap chain) is unaffected by removing those children.
            let detached = unsafe {
                composition
                    .comp_visual
                    .RemoveAllVisuals()
                    .and_then(|()| composition.comp_device.Commit())
            };
            if let Err(error) = detached {
                log::error!("Cannot discard composition decorations: {error:#}");
                // Force recreation through the normal device-loss path.
                self.rotations_need_reset = true;
            }
            composition.rotations.active.clear();
            composition.rotations.disabled = true;
            return false;
        }
        !images.is_empty()
    }
}

impl DirectComposition {
    fn sync_rotations(
        &mut self,
        images: &[RotatingSvg],
        context: &ID3D11DeviceContext,
    ) -> Result<()> {
        let layers = &mut self.rotations.active;
        if layers.len() == images.len()
            && layers.iter().zip(images).all(|(layer, image)| {
                layer.image.bounds == image.bounds && same_art(&layer.image, image)
            })
        {
            return Ok(());
        }
        let device = &self.comp_device;
        let root = &self.comp_visual;
        for layer in layers.drain(images.len().min(layers.len())..) {
            unsafe { root.RemoveVisual(&layer.visual)? };
        }
        for (index, image) in images.iter().enumerate() {
            if let Some(layer) = layers.get_mut(index) {
                if same_art(&layer.image, image) {
                    if layer.image.bounds.origin != image.bounds.origin {
                        position(&layer.visual, image)?;
                        layer.image.bounds = image.bounds;
                    }
                    continue;
                }
                let visual = create_visual(device, context, image)?;
                unsafe {
                    root.RemoveVisual(&layer.visual)?;
                    root.AddVisual(&visual, true, None)?;
                }
                *layer = Layer {
                    image: image.clone(),
                    visual,
                };
            } else {
                let visual = create_visual(device, context, image)?;
                unsafe { root.AddVisual(&visual, true, None)? };
                layers.push(Layer {
                    image: image.clone(),
                    visual,
                });
            }
        }
        unsafe { device.Commit()? };
        log::trace!("Committed {} rotating SVG visuals", images.len());
        Ok(())
    }
}

fn same_art(old: &RotatingSvg, new: &RotatingSvg) -> bool {
    // The compositor owns the clock. Comparing the phase would restart the
    // animation every time text, cursor or pointer state happened to change.
    old.bounds.size == new.bounds.size
        && old.color == new.color
        && Arc::ptr_eq(&old.mask, &new.mask)
}

fn position(visual: &IDCompositionVisual, image: &RotatingSvg) -> Result<()> {
    unsafe {
        visual.SetOffsetX2(image.bounds.origin.x.0)?;
        visual.SetOffsetY2(image.bounds.origin.y.0)?;
    }
    Ok(())
}

fn create_visual(
    device: &IDCompositionDevice,
    context: &ID3D11DeviceContext,
    image: &RotatingSvg,
) -> Result<IDCompositionVisual> {
    let side = image.bounds.size.width.0 as u32;
    ensure!(
        (1..=256).contains(&side) && image.mask.len() == (side * side) as usize,
        "invalid composition mask dimensions"
    );
    let color = image.color.to_rgb();
    let mut bgra = Vec::with_capacity(image.mask.len() * 4);
    for coverage in image.mask.iter() {
        let alpha = *coverage as f32 * color.a;
        bgra.extend(
            [color.b, color.g, color.r, 1.0].map(|channel| (channel * alpha).round() as u8),
        );
    }
    let surface = unsafe {
        device.CreateSurface(
            side,
            side,
            RENDER_TARGET_FORMAT,
            DXGI_ALPHA_MODE_PREMULTIPLIED,
        )?
    };
    upload(context, &surface, side, &bgra)?;
    unsafe {
        let rotation = device.CreateRotateTransform()?;
        rotation.SetCenterX2(side as f32 * 0.5)?;
        rotation.SetCenterY2(side as f32 * 0.5)?;
        let animation = device.CreateAnimation()?;
        animation.AddCubic(0., image.phase * 360., 360., 0., 0.)?;
        animation.AddRepeat(1., 1.)?;
        rotation.SetAngle(&animation)?;
        let visual = device.CreateVisual()?;
        visual.SetContent(&surface)?;
        visual.SetTransform(&rotation)?;
        position(&visual, image)?;
        Ok(visual)
    }
}

fn upload(
    context: &ID3D11DeviceContext,
    surface: &IDCompositionSurface,
    side: u32,
    bgra: &[u8],
) -> Result<()> {
    let mut offset = POINT::default();
    let target: IDXGISurface = unsafe { surface.BeginDraw(None, &mut offset)? };
    let result = (|| -> Result<()> {
        let texture: ID3D11Texture2D = target.cast()?;
        // A composition surface can be a subrectangle of a shared texture.
        let left = u32::try_from(offset.x)?;
        let top = u32::try_from(offset.y)?;
        let region = D3D11_BOX {
            left,
            top,
            front: 0,
            right: left.checked_add(side).context("invalid surface offset")?,
            bottom: top.checked_add(side).context("invalid surface offset")?,
            back: 1,
        };
        ensure!(
            bgra.len() == (side * side * 4) as usize,
            "short composition texture"
        );
        unsafe {
            context.UpdateSubresource(
                &texture,
                0,
                Some(&region),
                bgra.as_ptr().cast(),
                side * 4,
                0,
            )
        };
        Ok(())
    })();
    drop(target);
    // EndDraw is mandatory even when texture acquisition failed.
    unsafe { surface.EndDraw()? };
    result
}
