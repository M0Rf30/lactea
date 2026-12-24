//! A few bytes of scan can cost a pass over the whole image, so the number of scans is limited.

#[test]
fn a_stream_with_endless_scans_is_rejected() {
    let data = include_bytes!("fixtures/gray_19x13.jpg");
    assert!(lactea_jpeg::decode_rgba(data).is_ok());
    let last_scan = data.windows(2).rposition(|w| w == [0xff, 0xda]).unwrap();
    let (head, scan) = data[..data.len() - 2].split_at(last_scan);
    let mut endless = head.to_vec();
    for _ in 0..200 {
        endless.extend_from_slice(scan);
    }
    endless.extend_from_slice(&[0xff, 0xd9]);
    let e = lactea_jpeg::decode_rgba(&endless).unwrap_err();
    assert_eq!(e.reason(), "too many scans");
}
