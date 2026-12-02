//! Minimal Ogg demuxer for single-stream Opus files (RFC 3533, RFC 7845).

#[derive(Debug)]
pub struct OpusHead {
    pub channels: u8,
    pub pre_skip: u16,
    pub input_sample_rate: u32,
    pub output_gain: i16,
    pub mapping_family: u8,
}

pub struct OggOpus {
    pub head: OpusHead,
    pub packets: Vec<Vec<u8>>,
}

fn read_packets(data: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let mut packets = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut serial: Option<u32> = None;
    let mut p = 0usize;
    while p + 27 <= data.len() {
        if &data[p..p + 4] != b"OggS" {
            return Err(format!("bad capture pattern at {p}"));
        }
        let page_serial = u32::from_le_bytes(data[p + 14..p + 18].try_into().unwrap());
        let nseg = data[p + 26] as usize;
        let lacing = data
            .get(p + 27..p + 27 + nseg)
            .ok_or_else(|| format!("truncated segment table at {p}"))?;
        let mut q = p + 27 + nseg;
        let ours = *serial.get_or_insert(page_serial) == page_serial;
        for &l in lacing {
            let seg = data
                .get(q..q + l as usize)
                .ok_or_else(|| format!("truncated page body at {q}"))?;
            if ours {
                cur.extend_from_slice(seg);
                if l < 255 {
                    packets.push(std::mem::take(&mut cur));
                }
            }
            q += l as usize;
        }
        p = q;
    }
    Ok(packets)
}

pub fn parse(data: &[u8]) -> Result<OggOpus, String> {
    let mut packets = read_packets(data)?;
    if packets.len() < 2 {
        return Err("missing Opus headers".into());
    }
    let h = &packets[0];
    if h.len() < 19 || &h[..8] != b"OpusHead" {
        return Err("first packet is not OpusHead".into());
    }
    let head = OpusHead {
        channels: h[9],
        pre_skip: u16::from_le_bytes([h[10], h[11]]),
        input_sample_rate: u32::from_le_bytes(h[12..16].try_into().unwrap()),
        output_gain: i16::from_le_bytes([h[16], h[17]]),
        mapping_family: h[18],
    };
    packets.drain(..2);
    Ok(OggOpus { head, packets })
}
