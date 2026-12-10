use wuziqi::board::SIZE;

pub fn fixture() -> Vec<u8> {
    let header = [1_u32, SIZE as u32, 6, 4096, 128, 32, 3];
    let weights = 4096 * 128 + 128 + 32 * 128 + 32 + 3 * 32 + 3;
    let mut bytes = b"GOMV".to_vec();
    bytes.extend(header.into_iter().flat_map(u32::to_le_bytes));
    let mut state = 7_u32;
    for _ in 0..weights {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let weight = (state >> 24) as f32 * (0.04 / 255.0) - 0.01;
        bytes.extend(weight.to_le_bytes());
    }
    bytes
}
