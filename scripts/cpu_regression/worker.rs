#[test]
fn cpu_regression_worker() {
    use std::io::{BufRead, Write};
    let mut engine = std::env::var("MODEL").ok().map(|path| {
        let loader = oktin_loader::SafeTensorsLoader::open(path).unwrap();
        let mut e = CpuResidentEngine::load(&loader, 2048, true).unwrap();
        e.sampling.temperature = 0.;
        e.repetition_penalty = 1.;
        e
    });
    let raw: Vec<u8> = (0..896 * 896)
        .flat_map(|i| f32_to_bf16_bits((i as f32 * 0.013).sin()).to_le_bytes())
        .collect();
    let mut w = HostWeight::from_bf16(&raw, 896, 896, true);
    w.repack_q4_4row_tiles();
    let xs: Vec<_> = (0..64)
        .map(|j| {
            PreparedInput::new(
                (0..896)
                    .map(|i| ((i + j * 11) as f32 * 0.023).cos())
                    .collect(),
            )
        })
        .collect();
    for line in std::io::stdin().lock().lines() {
        let n: usize = line.unwrap().parse().unwrap();
        let mut times = Vec::new();
        let mut output = Vec::new();
        if n == 1 || n == 64 {
            let mut out = vec![0.; 896 * n];
            let start = std::time::Instant::now();
            for _ in 0..512 / n {
                w.matmul(&xs[..n], std::hint::black_box(&mut out));
            }
            times.push(start.elapsed().as_nanos());
            assert!(out.iter().all(|x| x.is_finite()) && out.iter().any(|x| *x != 0.));
            output.extend(out.iter().map(|x| x.to_bits()));
        } else {
            let e = engine.as_mut().unwrap();
            let warm = n == 0;
            let file = if warm { 1500 } else { n };
            let ids: Vec<u32> = std::fs::read_to_string(format!("{file}.ids"))
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            e.truncate_kv(0);
            if warm {
                e.generate_stream(&ids, 16, None, |_| true);
            }
            let start = std::time::Instant::now();
            let (hit, _, _) = e.generate_stream(&ids, if n == 40 { 64 } else { 16 }, None, |x| {
                times.push(start.elapsed().as_nanos());
                output.push(x);
                true
            });
            assert_eq!(hit, if warm { ids.len() - 1 } else { 0 });
        }
        println!("REG {n} {times:?} {output:?}");
        std::io::stdout().flush().unwrap();
    }
}
