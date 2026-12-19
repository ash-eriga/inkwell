#[test]
#[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation, reason = "Bounded fixture values and rounded int8 conversions mirror device quantization")]
fn f16_dp4a_panel_and_dot_oracle() {
    fn source(row: usize, block: usize, j: usize) -> i32 {
        if block == 0 { return 0; }
        if j == 31 { return 127; }
        i32::try_from((row * 13 + block * 7 + j * 19) % 51).expect("remainder fits") - 25
    }
    fn panel(rows: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
        let mut bytes = vec![0; rows * k];
        let mut scales = vec![0.0; rows * k / 32];
        for r in 0..rows {
            for b in 0..k / 32 {
                let vals: [i32; 32] = std::array::from_fn(|j| source(r, b, j));
                let scale = vals.iter().map(|v| v.abs()).max().unwrap() as f32 / 127.0;
                let p = b * rows + r;
                scales[p] = scale;
                for (j, v) in vals.into_iter().enumerate() {
                    bytes[p * 32 + j] = if scale == 0.0 { 0 } else {
                        ((v as f32 / scale).round_ties_even().clamp(-127.0, 127.0)) as i8
                    };
                }
            }
        }
        (bytes, scales)
    }
    for (n, k) in [(256, 8192), (8192, 256), (256, 2048), (512, 2048), (64, 2048)] {
        let (w, wd) = panel(n, k);
        for m in [17, 64, 65, 256, 257, 512] {
            let (x, xd) = panel(m, k);
            assert!(w.len() + x.len() + 4 * (wd.len() + xd.len()) <= 16 * 1024 * 1024);
            for (r, c) in [(0, 0), (m / 2, n / 2), (m - 1, n - 1)] {
                let mut actual = 0f32;
                let mut expected = 0i32;
                for b in 0..k / 32 {
                    let xp = b * m + r;
                    let wp = b * n + c;
                    let mut dot = 0i32;
                    for j in 0..32 {
                        dot += i32::from(x[xp * 32 + j]) * i32::from(w[wp * 32 + j]);
                        expected += source(r, b, j) * source(c, b, j);
                    }
                    actual = (dot as f32).mul_add(xd[xp] * wd[wp], actual);
                }
                assert_eq!(actual.to_bits(), (expected as f32).to_bits());
            }
        }
    }
}
