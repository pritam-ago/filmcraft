use std::sync::Arc;

use filmcraft_geom::Vec2;
use filmcraft_project::ClipId;
use filmcraft_time::Tick;
use serde_json::json;

use crate::Session;
use crate::object_mask::{Follow, Follower, Frame, Matte, outline, start};

/// A model that "finds" a square moving 1 % of the width a frame, and loses it from frame `gone`.
struct Square {
    gone: usize,
}

impl Square {
    fn left(i: usize) -> f64 {
        0.2 + 0.01 * i as f64
    }
}

impl Follower for Square {
    fn follow(
        &self,
        what: &Follow,
        frame: &mut dyn FnMut(usize) -> Option<Frame>,
        cancel: &dyn Fn() -> bool,
        out: &mut dyn FnMut(usize, Matte),
    ) -> Result<(), String> {
        // outwards from the click, as a video model works
        for i in (what.prompt..what.count).chain((0..what.prompt).rev()) {
            if cancel() {
                return Ok(());
            }
            let f = frame(i).ok_or("no frame")?;
            let (l, r) = ((Self::left(i) * f.w as f64) as usize, ((Self::left(i) + 0.2) * f.w as f64) as usize);
            let (t, b) = (f.h * 3 / 10, f.h * 7 / 10);
            let prob = (0..f.w * f.h).map(|k| f32::from(i < self.gone && (l..r).contains(&(k % f.w)) && (t..b).contains(&(k / f.w)))).collect();
            out(i, Matte { prob, w: f.w, h: f.h });
        }
        Ok(())
    }
}

fn demo() -> (Session, ClipId, Tick) {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    let it = s.active_sequence().unwrap().video_tracks[0].items[0].clone();
    s.set_playhead(it.start + Tick(it.duration.0 / 2));
    s.state.selection = vec![it.id];
    let frame = s.project.item_rate(it.item).frame_duration();
    (s, it.id, frame)
}

/// The mask's horizontal extent `step` frames from the playhead (fractions of the picture), or
/// `None` where it covers nothing.
fn extent(s: &Session, clip: ClipId, t: Tick) -> Option<(f64, f64)> {
    let it = s.active_sequence().unwrap().find_item(clip).unwrap().1;
    let mask = &it.effects.iter().find(|e| e.effect == "opacity").unwrap().masks[0];
    let path = mask.path_at(it.source_time_at(t));
    let w = f64::from(filmcraft_render::source_size(&s.project, it.item).unwrap().0);
    (!path.is_empty()).then(|| path.bounds()).map(|(lo, hi)| (lo.x / w, hi.x / w))
}

#[test]
fn a_clicked_object_is_masked_on_every_frame_both_ways() {
    let (mut s, clip, frame) = demo();
    let before = s.project.clone();
    let t = s.playhead();
    let r = start(&mut s, &json!({"points": [{"at": [500, 540]}], "frames": 4, "wait": true}), Arc::new(Square { gone: 8 })).unwrap();
    assert_eq!(r["frames"], 9);
    // the clicked frame is the fifth of nine; the mask follows the square before and after it
    for i in 0..8usize {
        let (l, r) = extent(&s, clip, t + Tick(frame.0 * (i as i64 - 4))).unwrap();
        assert!((l - Square::left(i)).abs() < 0.005 && (r - Square::left(i) - 0.2).abs() < 0.005, "frame {i}: {l}..{r}");
    }
    assert_eq!(extent(&s, clip, t + Tick(frame.0 * 4)), None, "the object has left the picture");
    // creating the mask and all its keyframes are one undo step
    s.undo();
    assert!(s.project == before);
}

#[test]
fn only_the_object_shows_and_nothing_does_once_it_has_left() {
    let (mut s, _, frame) = demo();
    let plain = s.render_program(0.25).unwrap();
    start(&mut s, &json!({"points": [{"at": [500, 540]}], "frames": 1, "wait": true}), Arc::new(Square { gone: 2 })).unwrap();
    let cut = s.render_program(0.25).unwrap();
    let at = |img: &filmcraft_render::Image, x: f64| img.get((img.w as f64 * x) as usize, img.h / 2);
    let mid = Square::left(1) + 0.1;
    assert_eq!(at(&cut, mid), at(&plain, mid), "inside the object the picture is unchanged");
    assert_ne!(at(&cut, 0.8), at(&plain, 0.8), "the background is gone");
    s.set_playhead(s.playhead() + frame);
    let left = s.render_program(0.25).unwrap();
    assert_eq!(at(&left, mid), at(&cut, 0.8), "nothing shows after the object has left");
}

#[test]
fn unusable_requests_change_nothing() {
    let (mut s, _, _) = demo();
    let before = s.project.clone();
    for p in [
        json!({}),
        json!({"points": []}),
        json!({"points": [{"at": [10, 10], "include": false}]}),
        json!({"points": [{"at": [-5, 10]}]}),
        json!({"points": [{"at": [1e9, 10]}]}),
        json!({"points": [{"at": "x"}]}),
    ] {
        assert!(start(&mut s, &p, Arc::new(Square { gone: 9 })).is_err(), "{p}");
    }
    assert!(s.project == before);
}

#[test]
fn an_outline_keeps_the_largest_piece() {
    let (w, h) = (60usize, 40usize);
    let inside = |x: usize, y: usize| ((5..35).contains(&x) && (5..35).contains(&y)) || ((50..55).contains(&x) && (5..10).contains(&y));
    let prob = (0..w * h).map(|k| f32::from(inside(k % w, k / w))).collect();
    let (lo, hi) = outline(&Matte { prob, w, h }, Vec2::new(2.0, 2.0)).unwrap().bounds();
    assert!((lo.x - 10.0).abs() < 2.0 && (hi.x - 70.0).abs() < 2.0, "{lo:?}..{hi:?}");
}
