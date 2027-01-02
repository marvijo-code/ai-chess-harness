//! Search settings. In the playing build they are plain constants. With
//! `--features lab` they can be changed over UCI, so `lab tune` can let games
//! decide their values.

macro_rules! knobs {
    ($($name:ident = $value:expr, $step:expr;)*) => {
        #[cfg(not(feature = "lab"))]
        mod values {
            $(#[inline(always)] pub const fn $name() -> i32 { $value })*
        }
        #[cfg(feature = "lab")]
        mod values {
            use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
            mod cells {
                use super::AtomicI32;
                $(#[allow(non_upper_case_globals)] pub static $name: AtomicI32 = AtomicI32::new($value);)*
            }
            $(#[inline(always)] pub fn $name() -> i32 { cells::$name.load(Relaxed) })*
            /// Name, value in the source, size of a noticeable change.
            pub const LIST: &[(&str, i32, i32)] = &[$((stringify!($name), $value, $step)),*];
            pub fn set(name: &str, value: i32) -> bool {
                match name {
                    $(stringify!($name) => cells::$name.store(value, Relaxed),)*
                    _ => return false,
                }
                true
            }
        }
        pub use values::*;
    };
}

knobs! {
    hold_margin = 75, 10;
    hold_improving = 60, 12;
    razor_base = 220, 40;
    razor_slope = 230, 40;
    null_base = 4096, 400;
    null_slope = 341, 50;
    null_gap = 200, 35;
    null_allow = 130, 30;
    capture_cut = 190, 30;
    count_base = 4096, 800;
    count_slope = 1024, 150;
    skip_base = 110, 20;
    skip_slope = 85, 12;
    skip_history = 200, 40;
    history_floor = 3200, 600;
    quiet_loss = 24, 5;
    capture_loss = 85, 14;
    only_margin = 16, 4;
    only_double = 18, 5;
    late_quiet = 768, 130;
    late_quiet_slope = 445, 35;
    late_capture = 102, 120;
    late_capture_slope = 301, 35;
    late_worse = 1024, 200;
    late_cut = 1500, 250;
    late_pv = 1024, 200;
    late_check = 900, 200;
    late_history = 114, 20;
    late_hash_capture = 800, 200;
    late_fails = 900, 200;
    late_known = 900, 200;
    deeper = 45, 12;
    shallower = 8, 4;
    quiet_floor = 150, 25;
    window = 14, 3;
    learn_gap = 96, 16;
    reward_slope = 170, 30;
    reward_top = 1700, 250;
    blame_slope = 220, 35;
    blame_top = 1500, 250;
}
