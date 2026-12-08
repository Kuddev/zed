use std::{cell::Cell, rc::Rc};

use crate::{
    Context, Entity, StyleRefinement, TestAppContext, Window, WindowControlArea, div, prelude::*,
    px, size,
};

struct Controls {
    renders: Rc<Cell<usize>>,
    show_close: bool,
}

impl Render for Controls {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.renders.set(self.renders.get() + 1);
        div()
            .id("title")
            .size_full()
            .window_control_area(WindowControlArea::Drag)
            .when(self.show_close, |title| {
                title.child(
                    div()
                        .id("close")
                        .debug_selector(|| "close".into())
                        .size(px(32.0))
                        .window_control_area(WindowControlArea::Close),
                )
            })
    }
}

struct Host {
    controls: Entity<Controls>,
    show_controls: bool,
    show_suffix: bool,
}

impl Render for Host {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .when(self.show_controls, |root| {
                root.child(
                    self.controls
                        .clone()
                        .cached(StyleRefinement::default().size_full()),
                )
            })
            .when(self.show_suffix, |root| {
                root.child(
                    div()
                        .absolute()
                        .top(px(100.0))
                        .size(px(20.0))
                        .debug_selector(|| "close".into()),
                )
            })
    }
}

#[gpui::test]
fn cached_window_controls_survive_replay_and_disappear_when_removed(cx: &mut TestAppContext) {
    let renders = Rc::new(Cell::new(0));
    let window = cx.open_window(size(px(400.0), px(300.0)), |_, cx| Host {
        controls: cx.new(|_| Controls {
            renders: renders.clone(),
            show_close: true,
        }),
        show_controls: true,
        show_suffix: false,
    });
    cx.run_until_parked();
    let count = renders.get();
    for _ in 0..3 {
        window.update(cx, |_, _, cx| cx.notify()).unwrap();
        cx.run_until_parked();
        window
            .update(cx, |_, window, _| {
                let frame = &window.rendered_frame;
                let bounds = window
                    .debug_bounds_for_selector("close")
                    .expect("retained close bounds");
                let hits = frame.hit_test(bounds.center());
                assert_eq!(frame.window_control_hitboxes.len(), 2);
                assert!(frame.window_control_hitboxes.iter().any(|(area, hit)| {
                    *area == WindowControlArea::Close && hits.ids.contains(&hit.id)
                }));
            })
            .unwrap();
        assert_eq!(
            renders.get(),
            count,
            "the control subtree must really be cached"
        );
    }
    window
        .update(cx, |root, _, cx| {
            root.controls.update(cx, |controls, cx| {
                controls.show_close = false;
                cx.notify();
            });
        })
        .unwrap();
    cx.run_until_parked();
    window
        .update(cx, |_, window, _| {
            assert!(window.debug_bounds_for_selector("close").is_none());
            assert_eq!(window.rendered_frame.window_control_hitboxes.len(), 1);
            assert_eq!(
                window.rendered_frame.window_control_hitboxes[0].0,
                WindowControlArea::Drag
            );
        })
        .unwrap();
    window
        .update(cx, |root, _, cx| {
            root.show_controls = false;
            cx.notify();
        })
        .unwrap();
    cx.run_until_parked();
    window
        .update(cx, |_, window, _| {
            assert!(window.rendered_frame.window_control_hitboxes.is_empty());
        })
        .unwrap();
}

#[gpui::test]
fn cached_debug_bounds_replay_only_their_subtree_in_paint_order(cx: &mut TestAppContext) {
    let window = cx.open_window(size(px(400.0), px(300.0)), |_, cx| Host {
        controls: cx.new(|_| Controls {
            renders: Rc::new(Cell::new(0)),
            show_close: true,
        }),
        show_controls: true,
        show_suffix: true,
    });
    cx.run_until_parked();
    for visible in [true, false, true, false] {
        window
            .update(cx, |root, _, cx| {
                root.show_suffix = visible;
                cx.notify();
            })
            .unwrap();
        cx.run_until_parked();
        window
            .update(cx, |_, window, _| {
                let bounds = window
                    .debug_bounds_for_selector("close")
                    .expect("close bounds");
                assert_eq!(
                    bounds.size,
                    size(
                        px(if visible { 20.0 } else { 32.0 }),
                        px(if visible { 20.0 } else { 32.0 })
                    )
                );
            })
            .unwrap();
    }
}
