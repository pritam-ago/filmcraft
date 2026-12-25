//! Cutting an object out by clicking it: `masks.fromObject`.
//!
//! A tracking model ([`Follower`]) turns points on the object into a matte for every frame of the
//! clip. Each matte's outline becomes an ordinary [`MaskPath`] keyframe, so the result is a normal,
//! editable mask: feather, expansion, export, undo and the project format need nothing new.
//!
//! Only the largest outline of a matte is kept: holes and separate pieces are dropped. A frame the
//! object is not in gets an empty path, which covers nothing.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use filmcraft_geom::Vec2;
use filmcraft_project::{MaskPath, MaskVertex};
use filmcraft_time::Tick;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, bad, bool_p, time_p, u64_p};
use crate::masks::{MaskSel, PendingTrack, lock};
use crate::{EngineError, Result, Session};

const ID: &str = "masks.fromObject";
const LABEL: &str = "Mask Object";

/// Longest side of the frames the model sees. Models work at 1024 px; the outline is in clip pixels.
const MODEL_MAX_SIDE: f64 = 1024.0;

/// A decoded frame: straight RGB 0–1, row-major.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub rgb: Vec<[f32; 3]>,
    pub w: usize,
    pub h: usize,
}

/// A point the user clicked, in frame pixels: on the object, or on something to leave out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjectPoint {
    pub at: [f32; 2],
    pub include: bool,
}

/// What to follow: `count` frames, with the points clicked on frame `prompt`.
#[derive(Clone, Debug)]
pub struct Follow {
    pub count: usize,
    pub prompt: usize,
    pub points: Vec<ObjectPoint>,
}

/// The object on one frame: how likely each pixel is part of it (0–1); all zero when it is absent.
#[derive(Clone, Debug, Default)]
pub struct Matte {
    pub prob: Vec<f32>,
    pub w: usize,
    pub h: usize,
}

/// A model that follows a clicked object through a clip.
pub trait Follower: Send + Sync {
    /// `frame(i)` decodes a frame, `cancel()` is polled between frames and `out(i, matte)` takes
    /// each frame as it is finished, in any order.
    fn follow(
        &self,
        what: &Follow,
        frame: &mut dyn FnMut(usize) -> Option<Frame>,
        cancel: &dyn Fn() -> bool,
        out: &mut dyn FnMut(usize, Matte),
    ) -> std::result::Result<(), String>;
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![crate::masks::spec(
        ID,
        LABEL,
        r#"{"clip":id?,"effect":index|id?="opacity","points":[{"at":[x,y],"include":bool?=true}],"time":ticks?,"frames":n?,"wait":bool?}"#,
        |s, p| {
            // check the request before loading a large model
            points(p)?;
            let model = load().map_err(|e| bad(ID, e))?;
            start(s, p, model)
        },
    )]
}

#[cfg(not(feature = "object-mask"))]
fn load() -> std::result::Result<Arc<dyn Follower>, String> {
    Err("this build has no object tracking".into())
}

#[cfg(feature = "object-mask")]
fn load() -> std::result::Result<Arc<dyn Follower>, String> {
    sam2::load()
}

fn points(p: &Value) -> Result<Vec<(Vec2, bool)>> {
    let list = p.get("points").and_then(Value::as_array).ok_or_else(|| bad(ID, "need `points`"))?;
    let out = list
        .iter()
        .map(|v| {
            let at = v.get("at").and_then(crate::masks::pt).filter(|q| q.x.is_finite() && q.y.is_finite())?;
            Some((at, bool_p(v, "include").unwrap_or(true)))
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| bad(ID, "each point is {\"at\":[x,y],\"include\":bool?}"))?;
    if !out.iter().any(|q| q.1) {
        return Err(bad(ID, "need at least one point on the object"));
    }
    Ok(out)
}

/// The largest outline of `m`, scaled by `scale` (clip pixels per matte pixel). Empty when the
/// object is not in the frame.
pub fn outline(m: &Matte, scale: Vec2) -> std::result::Result<MaskPath, String> {
    let (w, h) = (u32::try_from(m.w).map_err(|e| e.to_string())?, u32::try_from(m.h).map_err(|e| e.to_string())?);
    let alpha = m.prob.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
    let Some(path) = craft_trace::opaque_outline(w, h, alpha).map_err(|e| e.to_string())? else {
        return Ok(MaskPath::rect(0.0, 0.0, f64::from(w) * scale.x, f64::from(h) * scale.y));
    };
    let largest = path.subpaths.iter().max_by(|a, b| a.signed_area().abs().total_cmp(&b.signed_area().abs()));
    let vertices = largest.map(|sp| {
        let at = |x: f64, y: f64| Vec2::new(x * scale.x, y * scale.y);
        sp.anchors
            .iter()
            .map(|a| {
                let p = at(a.p.x, a.p.y);
                MaskVertex { p, t_in: at(a.h_in.x, a.h_in.y) - p, t_out: at(a.h_out.x, a.h_out.y) - p }
            })
            .collect()
    });
    Ok(MaskPath { vertices: vertices.unwrap_or_default(), closed: true })
}

/// Create the mask and start following the object; see [`crate::masks::poll`] for how its
/// keyframes arrive.
pub fn start(s: &mut Session, p: &Value, model: Arc<dyn Follower>) -> Result<Value> {
    let points = points(p)?;
    let clip = crate::masks::target_clip(s, p)?;
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let it = s.active_sequence().ok_or(EngineError::NoSequence)?.find_item(clip).ok_or_else(|| bad(ID, "no such clip"))?.1.clone();
    let src = s.source(it.item).ok_or_else(|| bad(ID, "the clip has no media"))?;
    let size = filmcraft_render::source_size(&s.project, it.item).ok_or_else(|| bad(ID, "the clip has no picture"))?;
    let size = Vec2::new(f64::from(size.0.max(1)), f64::from(size.1.max(1)));
    if points.iter().any(|(q, _)| q.x < 0.0 || q.y < 0.0 || q.x > size.x || q.y > size.y) {
        return Err(bad(ID, "a point is outside the picture"));
    }

    // the clip's media frames around the clicked one
    let fd = s.project.item_rate(it.item).frame_duration().0.max(1);
    let time = time_p(s, p, "").unwrap_or(s.playhead());
    let mt0 = it.source_time_at(time.clamp(it.start, it.end() - Tick(1)));
    let (a, b) = (it.source_time_at(it.start), it.source_time_at(it.end() - Tick(1)));
    let limit = u64_p(p, "frames").and_then(|n| i64::try_from(n).ok()).unwrap_or(i64::MAX);
    let before = ((mt0 - a.min(b)).0 / fd).clamp(0, limit);
    let after = ((a.max(b) - mt0).0 / fd).clamp(0, limit);
    let count = usize::try_from(before + after + 1).map_err(|e| bad(ID, e.to_string()))?;
    let prompt = usize::try_from(before).map_err(|e| bad(ID, e.to_string()))?;
    let first = mt0 - Tick(before * fd);

    let mut made = p.clone();
    if let Some(o) = made.as_object_mut() {
        // an empty path covers nothing, so the clip stays hidden until its first frame arrives;
        // start from the whole picture instead
        o.insert("path".into(), crate::masks::path_to_json(&MaskPath::rect(0.0, 0.0, size.x, size.y)));
    }
    let id = s.next_job_id();
    let made = crate::masks::create(s, &made, Some((LABEL, &crate::masks::merge_key(id))))?;
    let index = |k: &str| u64_p(&made, k).and_then(|n| usize::try_from(n).ok()).ok_or_else(|| bad(ID, "the mask was not created"));
    let target = MaskSel { clip, effect: index("effect")?, mask: index("mask")? };

    let job = crate::Job::new(id, LABEL.to_string(), crate::JobKind::Other);
    job.progress.total.store(count as u64, Ordering::Relaxed);
    let keys: Arc<Mutex<Vec<(Tick, MaskPath)>>> = Arc::default();
    let (prog, res, out) = (job.progress.clone(), job.result.clone(), keys.clone());
    let scale = (MODEL_MAX_SIDE / size.x.max(size.y)).min(1.0) as f32;
    let run = move || {
        let t0 = web_time::Instant::now();
        let at = |i: usize| first + Tick(fd * i as i64);
        // points in the pixels of the frames the model sees: the decoder picks the exact size
        let decode = |i: usize| -> Option<Frame> {
            let f = src.video_frame(filmcraft_media::FrameRequest { time: at(i), scale }).ok()?;
            let rgb = f.to_rgba8().as_chunks::<4>().0.iter().map(|c| [c[0], c[1], c[2]].map(|v| f32::from(v) / 255.0)).collect();
            Some(Frame { rgb, w: f.width as usize, h: f.height as usize })
        };
        let result = decode(prompt).ok_or_else(|| "can't decode the clip".to_string()).and_then(|f| {
            let k = Vec2::new(f.w as f64 / size.x, f.h as f64 / size.y);
            let points = points.iter().map(|(q, include)| ObjectPoint { at: [(q.x * k.x) as f32, (q.y * k.y) as f32], include: *include }).collect();
            let mut clicked = Some(f);
            let mut failed = None;
            model.follow(
                &Follow { count, prompt, points },
                &mut |i| if i == prompt { clicked.take().or_else(|| decode(i)) } else { decode(i) },
                &|| prog.cancel.load(Ordering::Relaxed),
                &mut |i, m| match outline(&m, Vec2::new(size.x / m.w.max(1) as f64, size.y / m.h.max(1) as f64)) {
                    Ok(path) => {
                        lock(&out).push((at(i), path));
                        let done = prog.done.fetch_add(1, Ordering::Relaxed) + 1;
                        *lock(&prog.status) = format!("Frame {done} of {count}");
                    }
                    Err(e) => failed = Some(e),
                },
            )?;
            failed.map_or(Ok(()), Err)
        });
        let done = prog.done.load(Ordering::Relaxed);
        let seconds = t0.elapsed().as_secs_f64();
        let result = match result {
            // stopping keeps the frames that are done
            Err(e) if !prog.cancel.load(Ordering::Relaxed) => {
                *lock(&prog.status) = format!("{e} ({done} frame(s) done)");
                Err(e)
            }
            _ => {
                *lock(&prog.status) = format!("Masked {done} frame(s) in {seconds:.1}s");
                Ok(filmcraft_export::Report { frames: done, seconds, render_fps: done as f64 / seconds.max(1e-6), ..Default::default() })
            }
        };
        prog.finished.store(true, Ordering::Relaxed);
        *lock(&res) = Some(result);
    };
    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    s.jobs.push(job);
    s.mask_jobs.push(PendingTrack::new(id, LABEL, target, seq_id, keys, s.document_epoch));
    if bool_p(p, "wait").unwrap_or(false) || cfg!(target_arch = "wasm32") {
        run();
        crate::masks::poll(s);
    } else {
        crate::export_tools::spawn_job(s, id, "filmcraft-mask-object", run)?;
    }
    let status = s.jobs.iter().find(|j| j.id == id).map(crate::Job::to_json).unwrap_or(Value::Null);
    Ok(json!({"job": id, "clip": clip.0, "effect": target.effect, "mask": target.mask, "frames": count, "status": status}))
}

/// SAM 2.1 through EffectCraft's port.
#[cfg(feature = "object-mask")]
mod sam2 {
    use super::{Arc, Follow, Follower, Frame, Matte};
    use effectcraft_segment::{ClipFrame, MaskModel, Prompt, TrackRequest};

    const MODEL: &str = "sam2.1-hiera-tiny";

    struct Sam2(Arc<effectcraft_sam2::mask::Sam2Mask>);

    pub fn load() -> Result<Arc<dyn Follower>, String> {
        let dir = crate::transcript::models_dir().ok_or("there is no folder for models")?;
        let file = dir.join(MODEL).join("model.safetensors");
        let bytes = std::fs::read(&file).map_err(|e| format!("the object model is not installed at {}: {e}", file.display()))?;
        Ok(Arc::new(Sam2(effectcraft_sam2::mask::load(&bytes)?)))
    }

    impl Follower for Sam2 {
        fn follow(
            &self,
            what: &Follow,
            frame: &mut dyn FnMut(usize) -> Option<Frame>,
            cancel: &dyn Fn() -> bool,
            out: &mut dyn FnMut(usize, Matte),
        ) -> Result<(), String> {
            let tracker = self.0.tracker().ok_or("this model can't follow objects")?;
            let prompt = Prompt { points: what.points.iter().map(|p| (p.at, p.include)).collect(), bbox: None, mask: None };
            let request = TrackRequest::single(0, what.count, vec![(i64::try_from(what.prompt).map_err(|e| e.to_string())?, prompt)]);
            tracker.track(
                &request,
                &mut |i| frame(usize::try_from(i).ok()?).map(|f| Arc::new(ClipFrame { rgb: f.rgb, w: f.w, h: f.h })),
                cancel,
                &mut |_, i, r| {
                    if let Ok(i) = usize::try_from(i) {
                        out(i, Matte { prob: r.prob, w: r.w, h: r.h });
                    }
                },
            )
        }
    }
}
