#![no_main]
libfuzzer_sys::fuzz_target!(|data: &[u8]| oxopus::fuzzing::ogg_parse(data));
