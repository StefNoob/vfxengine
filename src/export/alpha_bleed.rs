use image::RgbaImage;
use rayon::prelude::*;

/// Minimum alpha value required for a pixel to act as a color bleed seed.
/// Prevents ultra-low alpha fringe pixels (a = 1..7) from polluting transparent edges.
pub const SEED_ALPHA_THRESHOLD: u8 = 8;

/// Per-tile BFS RGB color dilation into low-alpha (`a < 8`) pixels.
/// Eliminates dark halo fringes under Roblox bilinear filtering & mipmapping
/// while preserving exact alpha values and NEVER bleeding colors across flipbook tile boundaries.
pub fn bleed_atlas_tiles(img: &mut RgbaImage, cols: u32, rows: u32, iterations: u32) {
    if iterations == 0 || cols == 0 || rows == 0 {
        return;
    }
    let w = img.width();
    let h = img.height();
    let tile_w = w / cols;
    let tile_h = h / rows;
    if tile_w == 0 || tile_h == 0 {
        return;
    }

    let raw = img.as_mut();
    let row_stride = (w as usize) * 4;
    let tile_count = (cols * rows) as usize;

    // Extract each rectangular tile into an owned buffer, dilate in parallel with rayon, write back.
    let tiles: Vec<(u32, u32, Vec<u8>)> = (0..tile_count)
        .into_par_iter()
        .map(|ti| {
            let col = (ti as u32) % cols;
            let row = (ti as u32) / cols;
            let ox = col * tile_w;
            let oy = row * tile_h;
            let mut tile_buf = vec![0u8; (tile_w as usize) * (tile_h as usize) * 4];
            let len = (tile_w as usize) * 4;
            for y in 0..tile_h {
                let src_off = ((oy + y) as usize) * row_stride + (ox as usize) * 4;
                let dst_off = (y as usize) * len;
                tile_buf[dst_off..dst_off + len].copy_from_slice(&raw[src_off..src_off + len]);
            }
            dilate_bfs(&mut tile_buf, tile_w, tile_h, iterations, false);
            (ox, oy, tile_buf)
        })
        .collect();

    let len = (tile_w as usize) * 4;
    for (ox, oy, tile_buf) in tiles {
        for y in 0..tile_h {
            let src_off = (y as usize) * len;
            let dst_off = ((oy + y) as usize) * row_stride + (ox as usize) * 4;
            raw[dst_off..dst_off + len].copy_from_slice(&tile_buf[src_off..src_off + len]);
        }
    }
}

/// Seamless horizontal wrap-around BFS alpha bleed for `BeamStrip` and `TrailStrip` textures.
/// Wraps X across left/right edges while clamping Y at top/bottom edges.
pub fn alpha_bleed_strip(img: &mut RgbaImage, radius: u32) {
    if radius == 0 {
        return;
    }
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return;
    }
    dilate_bfs(img.as_mut(), w, h, radius, true);
}

/// Level-order BFS frontier dilation: each pixel is visited at most once (O(W*H)),
/// seeding only from pixels with `alpha >= SEED_ALPHA_THRESHOLD` and isotropically
/// averaging finalized 8-connected neighbors (cardinal weight 2, diagonal weight 1).
fn dilate_bfs(buf: &mut [u8], w: u32, h: u32, radius: u32, wrap_x: bool) {
    let n = (w as usize) * (h as usize);
    if n == 0 || radius == 0 {
        return;
    }

    // state: 0 = unvisited, 1 = queued in current/next frontier, 2 = finalized
    let mut state = vec![0u8; n];
    let mut rgb = vec![[0u8; 3]; n];
    let wi = w as i32;
    let hi = h as i32;

    for i in 0..n {
        let a = buf[i * 4 + 3];
        if a >= SEED_ALPHA_THRESHOLD {
            state[i] = 2;
            rgb[i] = [buf[i * 4], buf[i * 4 + 1], buf[i * 4 + 2]];
        }
    }

    // Seed initial frontier: all unvisited pixels adjacent to a finalized seed.
    let mut ring: Vec<usize> = Vec::with_capacity(n / 8);
    for y in 0..hi {
        for x in 0..wi {
            let idx = (y * wi + x) as usize;
            if state[idx] != 2 {
                continue;
            }
            for dy in -1..=1 {
                let ny = y + dy;
                if ny < 0 || ny >= hi {
                    continue;
                }
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = if wrap_x {
                        (x + dx).rem_euclid(wi)
                    } else {
                        let tx = x + dx;
                        if tx < 0 || tx >= wi {
                            continue;
                        }
                        tx
                    };
                    let nidx = (ny * wi + nx) as usize;
                    if state[nidx] == 0 {
                        state[nidx] = 1;
                        ring.push(nidx);
                    }
                }
            }
        }
    }

    let mut computed: Vec<(usize, [u8; 3])> = Vec::new();
    let mut next_ring: Vec<usize> = Vec::new();

    for _ in 0..radius {
        if ring.is_empty() {
            break;
        }
        computed.clear();
        computed.reserve(ring.len());

        for &idx in &ring {
            let x = (idx as i32) % wi;
            let y = (idx as i32) / wi;
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            let mut sw = 0u32;

            for dy in -1..=1 {
                let ny = y + dy;
                if ny < 0 || ny >= hi {
                    continue;
                }
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = if wrap_x {
                        (x + dx).rem_euclid(wi)
                    } else {
                        let tx = x + dx;
                        if tx < 0 || tx >= wi {
                            continue;
                        }
                        tx
                    };
                    let nidx = (ny * wi + nx) as usize;
                    if state[nidx] == 2 {
                        let weight = if dx == 0 || dy == 0 { 2u32 } else { 1u32 };
                        sr += rgb[nidx][0] as u32 * weight;
                        sg += rgb[nidx][1] as u32 * weight;
                        sb += rgb[nidx][2] as u32 * weight;
                        sw += weight;
                    }
                }
            }

            if let (Some(r), Some(g), Some(b)) =
                (sr.checked_div(sw), sg.checked_div(sw), sb.checked_div(sw))
            {
                computed.push((idx, [r as u8, g as u8, b as u8]));
            }
        }

        // Finalize the entire ring simultaneously for isotropic propagation.
        for &(idx, col) in &computed {
            state[idx] = 2;
            rgb[idx] = col;
        }

        next_ring.clear();
        for &(idx, _) in &computed {
            let x = (idx as i32) % wi;
            let y = (idx as i32) / wi;
            for dy in -1..=1 {
                let ny = y + dy;
                if ny < 0 || ny >= hi {
                    continue;
                }
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = if wrap_x {
                        (x + dx).rem_euclid(wi)
                    } else {
                        let tx = x + dx;
                        if tx < 0 || tx >= wi {
                            continue;
                        }
                        tx
                    };
                    let nidx = (ny * wi + nx) as usize;
                    if state[nidx] == 0 {
                        state[nidx] = 1;
                        next_ring.push(nidx);
                    }
                }
            }
        }
        std::mem::swap(&mut ring, &mut next_ring);
    }

    for i in 0..n {
        if buf[i * 4 + 3] < SEED_ALPHA_THRESHOLD && state[i] == 2 {
            buf[i * 4] = rgb[i][0];
            buf[i * 4 + 1] = rgb[i][1];
            buf[i * 4 + 2] = rgb[i][2];
            // Original alpha (0 or 1..7) is strictly preserved!
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn bleeds_rgb_into_transparent_without_crossing_tiles() {
        let mut img = RgbaImage::from_pixel(16, 8, Rgba([0, 0, 0, 0]));
        // Tile (0,0) has a bright orange pixel near its right edge (x=7, y=4)
        img.put_pixel(7, 4, Rgba([255, 128, 0, 255]));
        bleed_atlas_tiles(&mut img, 2, 1, 4);

        // Inside tile (0,0) neighbor (x=6, y=4) must receive orange RGB with alpha == 0
        let inside = img.get_pixel(6, 4);
        assert_eq!(inside[3], 0, "alpha must remain 0");
        assert!(
            inside[0] > 200 && inside[1] > 100,
            "RGB must bleed inside tile: {inside:?}"
        );

        // Across boundary into tile (1,0) at (x=8, y=4) must remain untouched black
        let across = img.get_pixel(8, 4);
        assert_eq!(
            *across,
            Rgba([0, 0, 0, 0]),
            "bleed must never cross tile boundary"
        );
    }

    #[test]
    fn excludes_low_alpha_fringe_from_bleed_seeds() {
        // Case 1: Only a dark low-alpha pixel (a=3 < 8) -> must NOT seed transparent neighbors
        let mut lonely = RgbaImage::from_pixel(8, 8, Rgba([0, 0, 0, 0]));
        lonely.put_pixel(4, 4, Rgba([12, 12, 12, 3]));
        bleed_atlas_tiles(&mut lonely, 1, 1, 4);
        assert_eq!(*lonely.get_pixel(5, 4), Rgba([0, 0, 0, 0]));

        // Case 2: Bright cyan core (a=255) next to dark low-alpha fringe (a=3) next to transparent (a=0)
        // Fringe must NOT pollute transparent neighbor; core color replaces both fringe & transparent RGB!
        let mut img = RgbaImage::from_pixel(8, 8, Rgba([0, 0, 0, 0]));
        img.put_pixel(3, 4, Rgba([40, 220, 255, 255]));
        img.put_pixel(4, 4, Rgba([5, 5, 5, 3]));
        bleed_atlas_tiles(&mut img, 1, 1, 4);

        let fringe = img.get_pixel(4, 4);
        assert_eq!(fringe[3], 3, "original fringe alpha must be preserved");
        assert!(
            fringe[1] > 200 && fringe[2] > 240,
            "fringe RGB should inherit clean core color: {fringe:?}"
        );

        let beyond = img.get_pixel(5, 4);
        assert_eq!(beyond[3], 0, "transparent alpha must remain 0");
        assert!(
            beyond[1] > 200 && beyond[2] > 240,
            "transparent RGB should receive clean core color, not dark fringe: {beyond:?}"
        );
    }

    #[test]
    fn isolates_non_square_custom_grid_tiles() {
        // 4x2 rectangular atlas: 32x16 -> each tile is 8x8
        let mut img = RgbaImage::from_pixel(32, 16, Rgba([0, 0, 0, 0]));
        // Tile (1, 0) bottom-right corner at (x=15, y=7)
        img.put_pixel(15, 7, Rgba([255, 60, 200, 255]));
        bleed_atlas_tiles(&mut img, 4, 2, 4);

        // Inside tile (1, 0) at (14, 7) receives bleed
        let inside = img.get_pixel(14, 7);
        assert_eq!(inside[3], 0);
        assert!(inside[0] > 200 && inside[2] > 180);

        // Right neighbor in tile (2, 0) at (16, 7) must stay untouched
        assert_eq!(*img.get_pixel(16, 7), Rgba([0, 0, 0, 0]));
        // Bottom neighbor in tile (1, 1) at (15, 8) must stay untouched
        assert_eq!(*img.get_pixel(15, 8), Rgba([0, 0, 0, 0]));
    }

    #[test]
    fn strip_bleed_wraps_horizontally_and_clamps_vertically() {
        let mut img = RgbaImage::from_pixel(16, 8, Rgba([0, 0, 0, 0]));
        // Bright yellow pixel on the very right edge (x=15, y=0)
        img.put_pixel(15, 0, Rgba([255, 240, 20, 255]));
        alpha_bleed_strip(&mut img, 3);

        // Wraps across X from x=15 into x=0 at y=0
        let wrapped = img.get_pixel(0, 0);
        assert_eq!(wrapped[3], 0, "alpha must remain 0");
        assert!(
            wrapped[0] > 240 && wrapped[1] > 220,
            "strip bleed must wrap horizontally across X edge: {wrapped:?}"
        );

        // Must NOT wrap vertically from y=0 into y=7
        let bottom = img.get_pixel(15, 7);
        assert_eq!(
            *bottom,
            Rgba([0, 0, 0, 0]),
            "strip bleed must clamp vertically and never wrap Y"
        );
    }
}
