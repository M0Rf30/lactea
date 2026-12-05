//! A header may declare far more pixels than the file holds. The decode fails, but the planes it allocated up front
//! must not have been written to first (Linux: judged by the process's peak resident set).

#[cfg(target_os = "linux")]
fn peak_rss_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

/// SOI, a baseline SOF0 for a 16384x16384 grayscale image, EOI: no tables, no scan.
fn header_only() -> Vec<u8> {
    vec![
        0xff, 0xd8, 0xff, 0xc0, 0x00, 0x0b, 0x08, 0x40, 0x00, 0x40, 0x00, 0x01, 0x01, 0x11, 0x00,
        0xff, 0xd9,
    ]
}

#[test]
fn a_huge_declared_size_without_data_is_an_error_that_does_not_touch_the_planes() {
    #[cfg(target_os = "linux")]
    let before = peak_rss_kib();
    assert!(lactea_jpeg::decode_rgba(&header_only()).is_err());
    #[cfg(target_os = "linux")]
    {
        // the 256 MiB component plane was allocated; writing zeros to it would raise the peak by that much
        let grown = peak_rss_kib().saturating_sub(before);
        assert!(grown < 64 * 1024, "peak resident set grew by {grown} KiB");
    }
}
