use crate::audit::{compute_frame_thickness_norm, AuditReport};
#[cfg(test)]
use crate::recipe::GridSpec;
use crate::recipe::{BlendMode, Recipe};
use image::{codecs::gif::GifEncoder, codecs::gif::Repeat, Delay, Frame, Rgba, RgbaImage};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::Stdio;

fn srgb_to_linear(u: u8) -> f32 {
    let x = u as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(x: f32) -> u8 {
    let v = x.clamp(0.0, 1.0);
    let s = if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Accurate linear-light Roblox ParticleEmitter composite supporting continuous `LightEmission` & `Brightness`.
fn composite_bg_roblox(src: [u8; 4], bg: [u8; 3], light_emission: f32, brightness: f32) -> [u8; 4] {
    let a = src[3] as f32 / 255.0;
    if a <= 0.0001 {
        return [bg[0], bg[1], bg[2], 255];
    }
    let le = light_emission.clamp(0.0, 1.0);
    let br = brightness.clamp(0.4, 3.0);

    let sr = srgb_to_linear(src[0]) * br;
    let sg = srgb_to_linear(src[1]) * br;
    let sb = srgb_to_linear(src[2]) * br;

    let bgr = srgb_to_linear(bg[0]);
    let bgg = srgb_to_linear(bg[1]);
    let bgb = srgb_to_linear(bg[2]);

    let inv = 1.0 - a;
    let alpha_r = sr * a + bgr * inv;
    let alpha_g = sg * a + bgg * inv;
    let alpha_b = sb * a + bgb * inv;

    let add_r = bgr + sr * a;
    let add_g = bgg + sg * a;
    let add_b = bgb + sb * a;

    let r = alpha_r * (1.0 - le) + add_r * le;
    let g = alpha_g * (1.0 - le) + add_g * le;
    let b = alpha_b * (1.0 - le) + add_b * le;

    [
        linear_to_srgb_u8(r),
        linear_to_srgb_u8(g),
        linear_to_srgb_u8(b),
        255,
    ]
}

fn default_le_br(blend: BlendMode) -> (f32, f32) {
    match blend {
        BlendMode::Additive => (1.0, 1.0),
        BlendMode::Alpha => (0.0, 1.0),
        BlendMode::PremultipliedFire => (0.35, 1.15),
    }
}

/// Bilinear RGBA sampler inside a tile `(ox, oy, cw, ch)` for `u, v in [0, 1]`.
fn sample_tile_bilinear(
    atlas: &RgbaImage,
    ox: u32,
    oy: u32,
    cw: u32,
    ch: u32,
    u: f32,
    v: f32,
) -> [u8; 4] {
    if cw == 0 || ch == 0 {
        return [0, 0, 0, 0];
    }
    let fx = (u.clamp(0.0, 1.0) * (cw.saturating_sub(1) as f32)).max(0.0);
    let fy = (v.clamp(0.0, 1.0) * (ch.saturating_sub(1) as f32)).max(0.0);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(cw - 1);
    let y1 = (y0 + 1).min(ch - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let p00 = atlas.get_pixel(ox + x0, oy + y0).0;
    let p10 = atlas.get_pixel(ox + x1, oy + y0).0;
    let p01 = atlas.get_pixel(ox + x0, oy + y1).0;
    let p11 = atlas.get_pixel(ox + x1, oy + y1).0;

    let mut out = [0u8; 4];
    for k in 0..4 {
        let top = p00[k] as f32 * (1.0 - tx) + p10[k] as f32 * tx;
        let bot = p01[k] as f32 * (1.0 - tx) + p11[k] as f32 * tx;
        out[k] = (top * (1.0 - ty) + bot * ty).clamp(0.0, 255.0).round() as u8;
    }
    out
}

/// Aspect-preserving bilinear sample for rectangular tiles (e.g. 1024x256 Beam/Trail strips) inside a square box.
#[allow(clippy::too_many_arguments)]
fn sample_tile_fit(
    atlas: &RgbaImage,
    ox: u32,
    oy: u32,
    cw: u32,
    ch: u32,
    dx: u32,
    dy: u32,
    box_w: u32,
    box_h: u32,
) -> [u8; 4] {
    if cw == ch || box_w == 0 || box_h == 0 {
        let u = (dx as f32 + 0.5) / box_w.max(1) as f32;
        let v = (dy as f32 + 0.5) / box_h.max(1) as f32;
        return sample_tile_bilinear(atlas, ox, oy, cw, ch, u, v);
    }
    let tile_aspect = cw as f32 / ch.max(1) as f32;
    let box_aspect = box_w as f32 / box_h.max(1) as f32;
    let u = (dx as f32 + 0.5) / box_w as f32;
    let v = (dy as f32 + 0.5) / box_h as f32;
    if tile_aspect > box_aspect {
        let scale = tile_aspect / box_aspect;
        let v_adj = (v - 0.5) * scale + 0.5;
        if !(0.0..=1.0).contains(&v_adj) {
            return [0, 0, 0, 0];
        }
        sample_tile_bilinear(atlas, ox, oy, cw, ch, u, v_adj)
    } else {
        let scale = box_aspect / tile_aspect;
        let u_adj = (u - 0.5) * scale + 0.5;
        if !(0.0..=1.0).contains(&u_adj) {
            return [0, 0, 0, 0];
        }
        sample_tile_bilinear(atlas, ox, oy, cw, ch, u_adj, v)
    }
}

fn glyph_3x5(ch: char) -> [u8; 5] {
    match ch.to_ascii_uppercase() {
        '0' => [0b111, 0b101, 0b101, 0b101, 0b111],
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        '3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        '5' => [0b111, 0b100, 0b111, 0b001, 0b111],
        '6' => [0b111, 0b100, 0b111, 0b101, 0b111],
        '7' => [0b111, 0b001, 0b010, 0b010, 0b010],
        '8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        '9' => [0b111, 0b101, 0b111, 0b001, 0b111],
        'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
        'C' => [0b111, 0b100, 0b100, 0b100, 0b111],
        'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
        'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        'G' => [0b111, 0b100, 0b101, 0b101, 0b111],
        'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
        'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
        'J' => [0b001, 0b001, 0b001, 0b101, 0b111],
        'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
        'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
        'M' => [0b101, 0b111, 0b101, 0b101, 0b101],
        'N' => [0b111, 0b101, 0b101, 0b101, 0b101],
        'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
        'P' => [0b111, 0b101, 0b111, 0b100, 0b100],
        'Q' => [0b111, 0b101, 0b101, 0b111, 0b001],
        'R' => [0b111, 0b101, 0b110, 0b101, 0b101],
        'S' => [0b111, 0b100, 0b111, 0b001, 0b111],
        'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
        'U' => [0b101, 0b101, 0b101, 0b101, 0b111],
        'V' => [0b101, 0b101, 0b101, 0b101, 0b010],
        'W' => [0b101, 0b101, 0b101, 0b111, 0b101],
        'X' => [0b101, 0b101, 0b010, 0b101, 0b101],
        'Y' => [0b101, 0b101, 0b010, 0b010, 0b010],
        'Z' => [0b111, 0b001, 0b010, 0b100, 0b111],
        '-' => [0b000, 0b000, 0b111, 0b000, 0b000],
        '_' => [0b000, 0b000, 0b000, 0b000, 0b111],
        '+' => [0b000, 0b010, 0b111, 0b010, 0b000],
        '=' => [0b000, 0b111, 0b000, 0b111, 0b000],
        '%' => [0b101, 0b001, 0b010, 0b100, 0b101],
        '!' => [0b010, 0b010, 0b010, 0b000, 0b010],
        '?' => [0b110, 0b001, 0b010, 0b000, 0b010],
        '(' => [0b001, 0b010, 0b010, 0b010, 0b001],
        ')' => [0b100, 0b010, 0b010, 0b010, 0b100],
        '/' => [0b001, 0b001, 0b010, 0b100, 0b100],
        ':' => [0b000, 0b010, 0b000, 0b010, 0b000],
        '.' => [0b000, 0b000, 0b000, 0b000, 0b010],
        _ => [0b000, 0b000, 0b000, 0b000, 0b000],
    }
}

fn draw_text(img: &mut RgbaImage, text: &str, x0: i32, y0: i32, scale: i32, color: Rgba<u8>) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let mut cx = x0;
    for ch in text.chars() {
        let rows = glyph_3x5(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..3 {
                if (bits >> (2 - rx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = y0 + ry as i32 * scale + sy;
                            if px >= 0 && px < w && py >= 0 && py < h {
                                img.put_pixel(px as u32, py as u32, color);
                            }
                        }
                    }
                }
            }
        }
        cx += 4 * scale;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_contact_sheet_dims(
    atlas: &RgbaImage,
    cols: u32,
    rows: u32,
    title: &str,
    audit_score: u32,
    lineiness: f32,
    light_emission: f32,
    brightness: f32,
) -> RgbaImage {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let aw = atlas.width().max(1);
    let ah = atlas.height().max(1);
    let cell_w = (aw / cols).max(1);
    let cell_h = (ah / rows).max(1);
    let header_h = 34u32;
    let bg = [15u8, 17, 23];
    let div_col = Rgba([38, 44, 58, 255]);

    let mut out = RgbaImage::from_pixel(aw, ah + header_h, Rgba([bg[0], bg[1], bg[2], 255]));
    for y in 0..header_h {
        for x in 0..aw {
            out.put_pixel(x, y, Rgba([22, 26, 35, 255]));
        }
    }
    let header_text = format!(
        "{}  {}x{}  SCORE:{}  LINE:{:.1}",
        title, cols, rows, audit_score, lineiness
    );
    draw_text(
        &mut out,
        &header_text,
        12,
        11,
        2,
        Rgba([226, 232, 240, 255]),
    );

    for y in 0..ah {
        for x in 0..aw {
            let p = atlas.get_pixel(x, y).0;
            out.put_pixel(
                x,
                y + header_h,
                Rgba(composite_bg_roblox(p, bg, light_emission, brightness)),
            );
        }
    }

    for c in 1..cols {
        let x = c * cell_w;
        if x < aw {
            for y in header_h..(ah + header_h) {
                out.put_pixel(x, y, div_col);
            }
        }
    }
    for r in 1..rows {
        let y = header_h + r * cell_h;
        if y < ah + header_h {
            for x in 0..aw {
                out.put_pixel(x, y, div_col);
            }
        }
    }

    let num_scale = if cell_w >= 200 { 2 } else { 1 };
    let pad = if cell_w >= 200 { 8 } else { 4 };
    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let label = format!("{idx:02}");
            let lx = (c * cell_w) as i32 + pad;
            let ly = (header_h + r * cell_h) as i32 + pad;
            draw_text(
                &mut out,
                &label,
                lx + 1,
                ly + 1,
                num_scale,
                Rgba([0, 0, 0, 255]),
            );
            draw_text(
                &mut out,
                &label,
                lx,
                ly,
                num_scale,
                Rgba([180, 195, 218, 255]),
            );
        }
    }

    out
}

fn daylight_sky_bg(v: f32) -> [u8; 3] {
    if v < 0.72 {
        let t = v / 0.72;
        [
            (110.0 + 46.0 * t) as u8,
            (162.0 + 38.0 * t) as u8,
            (220.0 + 18.0 * t) as u8,
        ]
    } else {
        let t = (v - 0.72) / 0.28;
        [
            (116.0 - 16.0 * t) as u8,
            (122.0 - 16.0 * t) as u8,
            (130.0 - 14.0 * t) as u8,
        ]
    }
}

/// V4 daylight comparison using exact recipe `effective_dims`, `light_emission`, and `brightness`.
pub fn build_daylight_comparison_v4(
    atlas: &RgbaImage,
    recipe: &Recipe,
    daylight_score: f32,
) -> RgbaImage {
    let (cols, rows) = recipe.effective_dims();
    let le = match recipe.blend {
        BlendMode::Additive => recipe.roblox.light_emission.max(0.85),
        _ => recipe.roblox.light_emission,
    };
    build_daylight_comparison_impl(
        atlas,
        cols,
        rows,
        le,
        recipe.roblox.brightness,
        &recipe.name,
        daylight_score,
    )
}

fn build_daylight_comparison_impl(
    atlas: &RgbaImage,
    cols: u32,
    rows: u32,
    light_emission: f32,
    brightness: f32,
    title: &str,
    daylight_score: f32,
) -> RgbaImage {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let total_frames = (cols * rows) as usize;
    let cw = (atlas.width() / cols).max(1);
    let ch = (atlas.height() / rows).max(1);
    let sample_n = 8usize.min(total_frames.max(1));
    let cell_w_px = if total_frames == 1 && cw > ch {
        512u32
    } else if total_frames == 1 {
        320u32
    } else {
        160u32
    };
    let cell_h_px = if total_frames == 1 && cw > ch {
        192u32
    } else {
        160u32
    };
    let header_h = 34u32;
    let label_h = 22u32;
    let out_w = ((sample_n as u32) * cell_w_px).max(480);
    let out_h = header_h + label_h * 2 + cell_h_px * 2;

    let mut out = RgbaImage::from_pixel(out_w, out_h, Rgba([20, 24, 32, 255]));
    let title_str = format!(
        "{title}  DARK VS ROBLOX DAYLIGHT  DAY-VIS:{daylight_score:.0}/100  LE:{light_emission:.2}"
    );
    draw_text(&mut out, &title_str, 10, 11, 2, Rgba([230, 236, 244, 255]));

    draw_text(
        &mut out,
        "DARK ARENA",
        10,
        (header_h + 6) as i32,
        1,
        Rgba([180, 195, 215, 255]),
    );
    draw_text(
        &mut out,
        "ROBLOX DAYLIGHT SKYBOX / BASEPLATE",
        10,
        (header_h + label_h + cell_h_px + 6) as i32,
        1,
        Rgba([180, 195, 215, 255]),
    );

    let dark_bg = [16u8, 18, 24];
    for si in 0..sample_n {
        let fi = if sample_n > 1 {
            (si * (total_frames - 1)) / (sample_n - 1)
        } else {
            0
        };
        let col = (fi as u32) % cols;
        let row = (fi as u32) / cols;
        let ox = col * cw;
        let oy = row * ch;
        let dx0 = (si as u32) * cell_w_px;
        let y_dark0 = header_h + label_h;
        let y_day0 = header_h + label_h * 2 + cell_h_px;

        for dy in 0..cell_h_px {
            let v = dy as f32 / cell_h_px.max(1) as f32;
            let day_bg = daylight_sky_bg(v);
            for dx in 0..cell_w_px {
                let p = sample_tile_fit(atlas, ox, oy, cw, ch, dx, dy, cell_w_px, cell_h_px);
                out.put_pixel(
                    dx0 + dx,
                    y_dark0 + dy,
                    Rgba(composite_bg_roblox(p, dark_bg, light_emission, brightness)),
                );
                out.put_pixel(
                    dx0 + dx,
                    y_day0 + dy,
                    Rgba(composite_bg_roblox(p, day_bg, light_emission, brightness)),
                );
            }
        }
        let lbl = format!("{fi:02}");
        draw_text(
            &mut out,
            &lbl,
            dx0 as i32 + 5,
            y_dark0 as i32 + 5,
            1,
            Rgba([200, 210, 225, 255]),
        );
        draw_text(
            &mut out,
            &lbl,
            dx0 as i32 + 5,
            y_day0 as i32 + 5,
            1,
            Rgba([30, 38, 52, 255]),
        );
    }

    out
}

fn fps_to_gif_delay_cs(fps: f32, speed_scale: f32) -> u16 {
    let effective_fps = (fps * speed_scale).clamp(2.0, 60.0);
    let delay_ms = (1000.0 / effective_fps).round().max(20.0);
    ((delay_ms / 10.0).round() as u16).max(2)
}

pub fn save_animated_gif_dims(
    atlas: &RgbaImage,
    cols: u32,
    rows: u32,
    fps: f32,
    speed_scale: f32,
    blend: BlendMode,
    out_path: &Path,
) -> anyhow::Result<()> {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let cell_w = (atlas.width() / cols).max(1);
    let cell_h = (atlas.height() / rows).max(1);
    let bg = [14u8, 16, 21];
    let (le, br) = default_le_br(blend);

    let delay_cs = fps_to_gif_delay_cs(fps, speed_scale);
    let delay_ms = (delay_cs as u32) * 10;

    let file = BufWriter::new(File::create(out_path)?);
    let mut encoder = GifEncoder::new_with_speed(file, 25);
    encoder.set_repeat(Repeat::Infinite)?;

    for r in 0..rows {
        for c in 0..cols {
            let mut frame_img = RgbaImage::new(cell_w, cell_h);
            let ox = c * cell_w;
            let oy = r * cell_h;
            for y in 0..cell_h {
                for x in 0..cell_w {
                    let src = atlas.get_pixel(ox + x, oy + y).0;
                    frame_img.put_pixel(x, y, Rgba(composite_bg_roblox(src, bg, le, br)));
                }
            }
            let delay = Delay::from_numer_denom_ms(delay_ms, 1);
            let frame = Frame::from_parts(frame_img, 0, 0, delay);
            encoder.encode_frame(frame)?;
        }
    }
    Ok(())
}

/// Walks a GIF89a byte stream cleanly and patches every Graphic Control Extension (GCE) delay
/// to `new_delay_cs` (in centiseconds), producing `preview_slow.gif` with ZERO duplicate NeuQuant!
pub fn patch_gif_delays_bytes(bytes: &mut [u8], new_delay_cs: u16) -> usize {
    if bytes.len() < 14 || (&bytes[0..6] != b"GIF89a" && &bytes[0..6] != b"GIF87a") {
        return 0;
    }
    let packed = bytes[10];
    let mut pos = 13usize;
    if (packed & 0x80) != 0 {
        let gct_size = 3usize * (1usize << ((packed & 0x07) + 1));
        pos += gct_size;
    }

    let delay_le = new_delay_cs.to_le_bytes();
    let mut patched = 0usize;

    while pos < bytes.len() {
        match bytes[pos] {
            0x3B => break, // GIF Trailer
            0x21 => {
                // Extension introducer
                if pos + 2 >= bytes.len() {
                    break;
                }
                let label = bytes[pos + 1];
                if label == 0xF9 && pos + 8 <= bytes.len() && bytes[pos + 2] == 0x04 {
                    bytes[pos + 4] = delay_le[0];
                    bytes[pos + 5] = delay_le[1];
                    patched += 1;
                    pos += 8;
                } else {
                    pos += 2;
                    // Skip extension sub-blocks
                    while pos < bytes.len() {
                        let sz = bytes[pos] as usize;
                        pos += 1;
                        if sz == 0 {
                            break;
                        }
                        pos = pos.saturating_add(sz);
                    }
                }
            }
            0x2C => {
                // Image descriptor (10 bytes including 0x2C)
                if pos + 10 > bytes.len() {
                    break;
                }
                let img_packed = bytes[pos + 9];
                pos += 10;
                if (img_packed & 0x80) != 0 {
                    let lct_size = 3usize * (1usize << ((img_packed & 0x07) + 1));
                    pos += lct_size;
                }
                if pos >= bytes.len() {
                    break;
                }
                pos += 1; // LZW minimum code size
                while pos < bytes.len() {
                    let sz = bytes[pos] as usize;
                    pos += 1;
                    if sz == 0 {
                        break;
                    }
                    pos = pos.saturating_add(sz);
                }
            }
            _ => {
                pos += 1;
            }
        }
    }
    patched
}

/// Encodes `fast_path` once via NeuQuant and creates `slow_path` by patching GIF GCE frame delays
/// in memory — eliminating 100% of the duplicate NeuQuant quantization pass!
pub fn save_animated_gifs_pair(
    atlas: &RgbaImage,
    cols: u32,
    rows: u32,
    fps: f32,
    blend: BlendMode,
    fast_path: &Path,
    slow_path: &Path,
) -> anyhow::Result<()> {
    save_animated_gif_dims(atlas, cols, rows, fps, 1.0, blend, fast_path)?;
    let mut bytes = std::fs::read(fast_path)?;
    let slow_cs = fps_to_gif_delay_cs(fps, 0.35);
    let _ = patch_gif_delays_bytes(&mut bytes, slow_cs);
    std::fs::write(slow_path, &bytes)?;
    Ok(())
}

/// Direct clean RGBA->MP4 export via `ffmpeg` stdin pipe (zero 256-color GIF quantization artifacts,
/// exact FPS, runs independently in parallel with GIF encoding).
pub fn try_export_mp4_from_atlas(
    atlas: &RgbaImage,
    cols: u32,
    rows: u32,
    fps: f32,
    blend: BlendMode,
    mp4_path: &Path,
) -> bool {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let cell_w = (atlas.width() / cols).max(1);
    let cell_h = (atlas.height() / rows).max(1);
    let (le, br) = default_le_br(blend);
    let bg = [14u8, 16, 21];
    let fps_str = format!("{:.2}", fps.clamp(2.0, 60.0));
    let size_str = format!("{cell_w}x{cell_h}");

    let mut child = match crate::util::quiet_command("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &size_str,
            "-r",
            &fps_str,
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-movflags",
            "faststart",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            &mp4_path.to_string_lossy(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return false,
    };

    if let Some(mut stdin) = child.stdin.take() {
        let mut frame_buf = vec![0u8; (cell_w * cell_h * 4) as usize];
        for r in 0..rows {
            for c in 0..cols {
                let ox = c * cell_w;
                let oy = r * cell_h;
                let mut idx = 0usize;
                for y in 0..cell_h {
                    for x in 0..cell_w {
                        let px = composite_bg_roblox(atlas.get_pixel(ox + x, oy + y).0, bg, le, br);
                        frame_buf[idx..idx + 4].copy_from_slice(&px);
                        idx += 4;
                    }
                }
                if stdin.write_all(&frame_buf).is_err() {
                    break;
                }
            }
        }
        let _ = stdin.flush();
    }

    matches!(child.wait(), Ok(s) if s.success())
}

/// Picks an active post-peak erosion frame (`35–50%` of peak coverage) so Panel B NEVER renders a
/// solid black empty tail square!
pub fn pick_erode_frame(frame_coverages: &[f32], peak_fi: usize, total_frames: usize) -> usize {
    if total_frames <= 1 || frame_coverages.is_empty() {
        return 0;
    }
    let peak_cov = frame_coverages.get(peak_fi).copied().unwrap_or(0.0);
    if peak_cov < 0.005 {
        return peak_fi.min(total_frames - 1);
    }

    // 1. First post-peak frame dropping into the sweet-spot erosion band (30%..55% of peak)
    let lo = peak_cov * 0.30;
    let hi = peak_cov * 0.55;
    for (fi, &cov) in frame_coverages.iter().enumerate().skip(peak_fi + 1) {
        if cov >= lo && cov <= hi && cov >= 0.015 {
            return fi;
        }
    }

    // 2. Otherwise pick the post-peak active frame closest to 42% of peak (must have >5% of peak & >1.2% coverage)
    let target = peak_cov * 0.42;
    let min_vis = (peak_cov * 0.06).max(0.012);
    let mut best_post: Option<(usize, f32)> = None;
    for (fi, &cov) in frame_coverages.iter().enumerate().skip(peak_fi + 1) {
        if cov >= min_vis {
            let err = (cov - target).abs();
            if best_post.is_none_or(|(_, e)| err < e) {
                best_post = Some((fi, err));
            }
        }
    }
    if let Some((fi, _)) = best_post {
        return fi;
    }

    // 3. Fallback: last visibly active frame anywhere in the sequence (e.g. peak was the final active frame)
    if let Some(last_vis) = frame_coverages.iter().rposition(|&c| c >= min_vis) {
        if last_vis != peak_fi {
            return last_vis;
        }
    }

    // 4. Early build frame before peak if nothing after peak is visible
    for fi in (0..peak_fi).rev() {
        if frame_coverages[fi] >= min_vis {
            return fi;
        }
    }

    peak_fi.min(total_frames - 1)
}

#[cfg(test)]
/// AI Vision Diagnostic Board (`preview_board.png`, 1152 x 744):
/// - Row 1: 6 large bilinear-sampled keyframes on Dark Arena (incl. Frame 0 & Last Frame!)
/// - Row 2: Same 6 keyframes on Roblox Daytime Skybox / Baseplate (accurate `LightEmission`)
/// - Row 3: Onion-Skin Motion Trajectory | Pure Alpha Silhouette (Active Peak vs Active Erode) | Thickness Heatmap + Coverage Curve
pub fn build_vision_board(
    atlas: &RgbaImage,
    grid: GridSpec,
    blend: BlendMode,
    title: &str,
    audit: &AuditReport,
) -> RgbaImage {
    let (cols, rows) = grid.dims();
    let (le, br) = default_le_br(blend);
    build_vision_board_impl(atlas, cols, rows, le, br, title, audit)
}

/// V4 Vision Board using exact recipe `effective_dims`, `light_emission`, and `brightness`.
pub fn build_vision_board_v4(atlas: &RgbaImage, recipe: &Recipe, audit: &AuditReport) -> RgbaImage {
    let (cols, rows) = recipe.effective_dims();
    let le = match recipe.blend {
        BlendMode::Additive => recipe.roblox.light_emission.max(0.85),
        _ => recipe.roblox.light_emission,
    };
    build_vision_board_impl(
        atlas,
        cols,
        rows,
        le,
        recipe.roblox.brightness,
        &recipe.name,
        audit,
    )
}

fn build_vision_board_impl(
    atlas: &RgbaImage,
    cols: u32,
    rows: u32,
    light_emission: f32,
    brightness: f32,
    title: &str,
    audit: &AuditReport,
) -> RgbaImage {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let total_frames = (cols * rows) as usize;
    let cw = (atlas.width() / cols).max(1);
    let ch = (atlas.height() / rows).max(1);

    let key_n = 6usize;
    let cell_px = 192u32;
    let out_w = (key_n as u32) * cell_px; // 1152
    let header_h = 38u32;
    let lbl_h = 20u32;
    let panel_h = 264u32;
    let out_h = header_h + lbl_h * 2 + cell_px * 2 + lbl_h + panel_h; // 746

    let mut out = RgbaImage::from_pixel(out_w, out_h, Rgba([16, 19, 27, 255]));
    for y in 0..header_h {
        for x in 0..out_w {
            out.put_pixel(x, y, Rgba([24, 29, 41, 255]));
        }
    }

    let status_tag = if audit.passed { "PASS" } else { "FAIL!" };
    let top_issue = audit
        .issues
        .first()
        .map(|i| format!("  !{}", i.code))
        .unwrap_or_default();
    let hdr = format!(
        "{} {}x{} {}:{} LINE:{:.0} MASS:{:.0} NEG:{:.0} DAY:{:.0}{}",
        title,
        cols,
        rows,
        status_tag,
        audit.score,
        audit.lineiness_score,
        audit.thickness.mass_hierarchy_score,
        audit.negative_space_score,
        audit.daylight_visibility_score,
        top_issue
    );
    let hdr_col = if audit.passed {
        Rgba([232, 238, 248, 255])
    } else {
        Rgba([255, 165, 150, 255])
    };
    draw_text(&mut out, &hdr, 10, 13, 2, hdr_col);

    draw_text(
        &mut out,
        "KEYFRAMES / DARK ARENA (0..LAST)",
        10,
        (header_h + 6) as i32,
        1,
        Rgba([165, 180, 205, 255]),
    );
    draw_text(
        &mut out,
        "KEYFRAMES / ROBLOX DAYLIGHT SKYBOX (BILINEAR + LIGHT-EMISSION)",
        10,
        (header_h + lbl_h + cell_px + 6) as i32,
        1,
        Rgba([165, 180, 205, 255]),
    );

    let dark_bg = [15u8, 17, 23];
    // Include Frame 0 AND Last Frame so hard starts/ends & loop seams are visible on Vision Board!
    let key_fracs = [0.0f32, 0.16, 0.36, 0.56, 0.78, 1.0];
    for (si, &frac) in key_fracs.iter().enumerate() {
        let fi = if total_frames > 1 {
            ((frac * (total_frames - 1) as f32).round() as usize).min(total_frames - 1)
        } else {
            0
        };
        let ox = ((fi as u32) % cols) * cw;
        let oy = ((fi as u32) / cols) * ch;
        let dx0 = (si as u32) * cell_px;
        let y_dark = header_h + lbl_h;
        let y_day = header_h + lbl_h * 2 + cell_px;

        for dy in 0..cell_px {
            let v = dy as f32 / cell_px as f32;
            let day_bg = daylight_sky_bg(v);
            for dx in 0..cell_px {
                let p = sample_tile_fit(atlas, ox, oy, cw, ch, dx, dy, cell_px, cell_px);
                out.put_pixel(
                    dx0 + dx,
                    y_dark + dy,
                    Rgba(composite_bg_roblox(p, dark_bg, light_emission, brightness)),
                );
                out.put_pixel(
                    dx0 + dx,
                    y_day + dy,
                    Rgba(composite_bg_roblox(p, day_bg, light_emission, brightness)),
                );
            }
        }
        let lbl = format!("{fi:02}");
        draw_text(
            &mut out,
            &lbl,
            dx0 as i32 + 6,
            y_dark as i32 + 6,
            1,
            Rgba([200, 214, 232, 255]),
        );
        draw_text(
            &mut out,
            &lbl,
            dx0 as i32 + 6,
            y_day as i32 + 6,
            1,
            Rgba([28, 36, 52, 255]),
        );
    }

    // Row 3: 3 diagnostic panels (384 px wide each)
    let pw = out_w / 3; // 384
    let py0 = header_h + lbl_h * 2 + cell_px * 2 + lbl_h;
    draw_text(
        &mut out,
        "ONION-SKIN MOTION",
        10,
        (py0 - lbl_h + 6) as i32,
        1,
        Rgba([120, 215, 255, 255]),
    );
    draw_text(
        &mut out,
        "ALPHA SILHOUETTE / NEG SPACE",
        pw as i32 + 10,
        (py0 - lbl_h + 6) as i32,
        1,
        Rgba([225, 232, 240, 255]),
    );
    draw_text(
        &mut out,
        "THICKNESS HEATMAP + CURVE",
        (pw * 2) as i32 + 10,
        (py0 - lbl_h + 6) as i32,
        1,
        Rgba([255, 198, 92, 255]),
    );

    // Panel A: Onion-Skin Motion Trajectory (5 tinted bilinear frames)
    let onion_tints: [(f32, [f32; 3]); 5] = [
        (0.12, [0.15, 0.78, 1.0]),
        (0.30, [0.22, 0.96, 0.68]),
        (0.50, [1.0, 0.88, 0.25]),
        (0.70, [1.0, 0.45, 0.22]),
        (0.88, [0.92, 0.24, 0.82]),
    ];
    let sq = panel_h - 24;
    let ax_off = (pw - sq) / 2;
    let ay_off = py0 + 12;
    for y in 0..sq {
        for x in 0..sq {
            let mut rgb = [10.0f32, 12.0, 18.0];
            for (frac, tint) in onion_tints {
                let fi = ((frac * (total_frames.saturating_sub(1)) as f32).round() as usize)
                    .min(total_frames.saturating_sub(1));
                let ox = ((fi as u32) % cols) * cw;
                let oy = ((fi as u32) / cols) * ch;
                let p = sample_tile_fit(atlas, ox, oy, cw, ch, x, y, sq, sq);
                let a = (p[3] as f32 / 255.0) * 0.58;
                rgb[0] += tint[0] * a * 200.0;
                rgb[1] += tint[1] * a * 200.0;
                rgb[2] += tint[2] * a * 200.0;
            }
            out.put_pixel(
                ax_off + x,
                ay_off + y,
                Rgba([
                    rgb[0].min(255.0) as u8,
                    rgb[1].min(255.0) as u8,
                    rgb[2].min(255.0) as u8,
                    255,
                ]),
            );
        }
    }

    // Panel B: Pure Alpha Silhouettes side-by-side (Peak vs Active Erode — never black tail!)
    let sil_sz = 172u32;
    let peak_fi = audit
        .frame_coverages
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(total_frames / 3)
        .min(total_frames.saturating_sub(1));
    let erode_fi = pick_erode_frame(&audit.frame_coverages, peak_fi, total_frames);

    for (slot, fi) in [peak_fi, erode_fi].iter().enumerate() {
        let ox = ((*fi as u32) % cols) * cw;
        let oy = ((*fi as u32) / cols) * ch;
        let sx0 = pw + 12 + (slot as u32) * (sil_sz + 16);
        let sy0 = py0 + 36;
        for dy in 0..sil_sz {
            for dx in 0..sil_sz {
                let a = sample_tile_fit(atlas, ox, oy, cw, ch, dx, dy, sil_sz, sil_sz)[3];
                let v = if a > 24 { 245u8 } else { (a / 3).min(40) };
                out.put_pixel(sx0 + dx, sy0 + dy, Rgba([v, v, v, 255]));
            }
        }
        let cov_pct = audit.frame_coverages.get(*fi).copied().unwrap_or(0.0) * 100.0;
        let tag = if slot == 0 {
            format!("PEAK {:02} ({:.0}%)", fi, cov_pct)
        } else {
            format!("ERODE {:02} ({:.0}%)", fi, cov_pct)
        };
        draw_text(
            &mut out,
            &tag,
            sx0 as i32 + 2,
            sy0 as i32 - 12,
            1,
            Rgba([190, 202, 220, 255]),
        );
    }
    let stats_txt = format!(
        "THIN:{:.0}%  MED:{:.0}%  THICK:{:.0}%",
        audit.thickness.thin_fraction * 100.0,
        audit.thickness.medium_fraction * 100.0,
        audit.thickness.thick_fraction * 100.0
    );
    draw_text(
        &mut out,
        &stats_txt,
        (pw + 14) as i32,
        (py0 + panel_h - 22) as i32,
        1,
        Rgba([160, 195, 225, 255]),
    );

    // Panel C: Thickness Heatmap + Coverage Curve with Y-scale label
    let hm_sz = 186u32;
    let hx0 = pw * 2 + 12;
    let hy0 = py0 + 18;
    let pox = ((peak_fi as u32) % cols) * cw;
    let poy = ((peak_fi as u32) / cols) * ch;
    let thick_map = compute_frame_thickness_norm(atlas, pox, poy, cw, ch);
    for dy in 0..hm_sz {
        for dx in 0..hm_sz {
            let sx = ((dx * cw) / hm_sz).min(cw - 1) as usize;
            let sy = ((dy * ch) / hm_sz).min(ch - 1) as usize;
            let d = thick_map[sy * cw as usize + sx];
            let col = if d <= 0.0 {
                Rgba([14, 17, 24, 255])
            } else if d < 0.045 {
                Rgba([242, 74, 74, 255])
            } else if d < 0.14 {
                Rgba([54, 198, 232, 255])
            } else {
                Rgba([255, 200, 74, 255])
            };
            out.put_pixel(hx0 + dx, hy0 + dy, col);
        }
    }

    // Coverage Sparkline next to heatmap
    let gx0 = hx0 + hm_sz + 14;
    let gw = pw.saturating_sub(hm_sz + 38);
    let gy0 = py0 + 28;
    let gh = 160u32;
    for y in 0..gh {
        for x in 0..gw {
            out.put_pixel(gx0 + x, gy0 + y, Rgba([22, 26, 36, 255]));
        }
    }
    let peak_cov = audit.frame_coverages.iter().copied().fold(0.0f32, f32::max);
    let max_cov = peak_cov.max(0.05);
    for x in 0..gw {
        let fi = ((x as f32 / gw.max(1) as f32) * (total_frames.saturating_sub(1)) as f32).round()
            as usize;
        let c = audit.frame_coverages.get(fi).copied().unwrap_or(0.0);
        let bh = ((c / max_cov) * (gh - 8) as f32).round() as u32;
        for y in 0..bh {
            out.put_pixel(gx0 + x, gy0 + gh - 1 - y, Rgba([72, 186, 255, 255]));
        }
    }
    let curve_lbl = format!("CURVE MAX:{:.0}%", peak_cov * 100.0);
    draw_text(
        &mut out,
        &curve_lbl,
        gx0 as i32 + 2,
        gy0 as i32 - 12,
        1,
        Rgba([165, 180, 205, 255]),
    );
    draw_text(
        &mut out,
        "RED:THIN CYAN:MED GOLD:MASS",
        hx0 as i32,
        (py0 + panel_h - 22) as i32,
        1,
        Rgba([210, 215, 224, 255]),
    );

    // Panel dividers
    let div = Rgba([40, 48, 64, 255]);
    for y in py0..out_h {
        out.put_pixel(pw, y, div);
        out.put_pixel(pw * 2, y, div);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::audit_flipbook;
    use crate::recipe::PlaybackMode;

    #[test]
    fn pick_erode_frame_never_selects_black_empty_tail() {
        // Late peak at frame 11, frames 14-15 are completely dead (0.0)
        let covs = vec![
            0.0, 0.08, 0.16, 0.22, 0.28, 0.34, 0.40, 0.44, 0.45, 0.46, 0.48, 0.50, 0.24, 0.08, 0.0,
            0.0,
        ];
        let erode = pick_erode_frame(&covs, 11, 16);
        assert_eq!(
            erode, 12,
            "should pick frame 12 (~48% of peak), not dead frame 15"
        );
        assert!(covs[erode] > 0.15);
    }

    #[test]
    fn glyph_3x5_supports_percent_plus_bang_question() {
        for ch in ['%', '+', '!', '?', ':', '/', '.', '-'] {
            let g = glyph_3x5(ch);
            assert!(
                g.iter().any(|&row| row != 0),
                "glyph '{ch}' must have lit pixels"
            );
        }
    }

    #[test]
    fn gif_delay_patch_updates_all_frames_without_reencoding() {
        let mut img = RgbaImage::from_pixel(64, 64, Rgba([220, 120, 40, 200]));
        img.put_pixel(32, 32, Rgba([255, 255, 255, 255]));
        let tmp = std::env::temp_dir().join("vfxengine_test_gif_patch");
        let _ = std::fs::create_dir_all(&tmp);
        let fast = tmp.join("fast.gif");
        let slow = tmp.join("slow.gif");

        save_animated_gifs_pair(&img, 2, 2, 30.0, BlendMode::PremultipliedFire, &fast, &slow)
            .expect("gif pair must save");
        let b_fast = std::fs::read(&fast).unwrap();
        let b_slow = std::fs::read(&slow).unwrap();
        assert_eq!(b_fast.len(), b_slow.len());
        assert_ne!(
            b_fast, b_slow,
            "slow gif GCE delays must differ from fast gif"
        );

        // Verify patched GIF decodes cleanly back as a valid GIF!
        let decoded = image::open(&slow).expect("patched slow GIF must decode cleanly");
        assert_eq!(decoded.width(), 32);
        assert_eq!(decoded.height(), 32);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn vision_board_handles_single_frame_beam_strip_without_panic() {
        let img = RgbaImage::from_pixel(512, 128, Rgba([255, 160, 40, 200]));
        let report = audit_flipbook(
            &img,
            GridSpec::Custom { cols: 1, rows: 1 },
            PlaybackMode::Loop,
        );
        let board = build_vision_board(
            &img,
            GridSpec::Custom { cols: 1, rows: 1 },
            BlendMode::PremultipliedFire,
            "beam_test",
            &report,
        );
        assert_eq!(board.width(), 1152);
        assert_eq!(board.height(), 746);
    }
}
