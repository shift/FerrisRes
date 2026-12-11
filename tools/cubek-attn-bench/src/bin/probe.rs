//! Compile probe 3: isolate the offending shared-memory idiom.
use cubecl::prelude::*;
use half::f16;
#[allow(non_camel_case_types)]
type half16 = f16;

#[cube(launch_unchecked)]
fn a_writeback(mem: &mut [f32], out: &mut [f32]) {
    let mut ss = Shared::<[f32]>::new_aligned_slice(256usize, 16usize);
    let i = UNIT_POS_X as usize;
    ss[i] = 1.0f32;
    sync_cube();
    let s = ss[i];
    ss[i] = s;
    out[i] = s;
}

#[cube(launch_unchecked)]
fn b_mutate_local(mem: &mut [f32], out: &mut [f32]) {
    let mut ss = Shared::<[f32]>::new_aligned_slice(256usize, 16usize);
    let i = UNIT_POS_X as usize;
    ss[i] = 1.0f32;
    sync_cube();
    let mut s = ss[i];
    if s > 2.0f32 {
        s = 2.0f32;
    }
    out[i] = s;
}

#[cube(launch_unchecked)]
fn c_readonly(mem: &mut [f32], out: &mut [f32]) {
    let mut ss = Shared::<[f32]>::new_aligned_slice(256usize, 16usize);
    let i = UNIT_POS_X as usize;
    ss[i] = 1.0f32;
    sync_cube();
    let s = ss[i];
    out[i] = s;
}

#[cube(launch_unchecked)]
fn d_cast(a: &[half16], b: &mut [half16]) {
    let mut sa = Shared::<[half16]>::new_aligned_slice(256usize, 16usize);
    let mut sb = Shared::<[half16]>::new_aligned_slice(256usize, 16usize);
    let i = UNIT_POS_X as usize;
    sa[i] = a[i];
    sb[i] = sa[i];
    b[i] = sb[i];
}

#[cube(launch_unchecked)]
fn e_three(mem: &mut [f32], out: &mut [f32]) {
    let mut so = Shared::<[f32]>::new_aligned_slice(256usize, 16usize);
    let mut st = Shared::<[f32]>::new_aligned_slice(256usize, 16usize);
    let mut sf = Shared::<[f32]>::new_aligned_slice(16usize, 16usize);
    let i = UNIT_POS_X as usize;
    so[i] = 1.0f32;
    st[i] = 2.0f32;
    sf[0] = 3.0f32;
    sync_cube();
    so[i] = so[i] * sf[i % 16usize] + st[i];
    sync_cube();
    out[i] = so[i];
}

fn main() {
    println!("probe3");
}

#[cube(launch_unchecked)]
fn f_conditional(mem: &mut [f32], out: &mut [f32]) {
    let mut smax = Shared::<[f32]>::new_aligned_slice(16usize, 16usize);
    let i = UNIT_POS_X as usize;
    smax[i % 16usize] = 1.0f32;
    sync_cube();
    let m_old = smax[i % 16usize];
    let mut m_new = m_old;
    let mut fac = 1.0f32;
    if 3.0f32 > m_old {
        m_new = 3.0f32;
        fac = (m_old - m_new).exp();
    }
    smax[i % 16usize] = m_new;
    out[i] = fac;
}

#[cube(launch_unchecked)]
fn g_lane_branch(mem: &mut [f32], out: &mut [f32]) {
    let mut ss = Shared::<[f32]>::new_aligned_slice(1024usize, 16usize);
    let mut smax = Shared::<[f32]>::new_aligned_slice(64usize, 16usize);
    let lane = (UNIT_POS_X % 32) as usize;
    let warp = (UNIT_POS_X / 32) as usize;
    if lane < 16usize {
        let row = warp * 16usize + lane;
        let base = warp * 256usize + lane * 16usize;
        let mut rowmax = -1.0e30f32;
        let mut c = 0usize;
        while c < 16usize {
            let s = ss[base + c] * 0.5f32;
            if s > rowmax {
                rowmax = s;
            }
            c += 1usize;
        }
        smax[row] = rowmax;
        out[row] = rowmax;
    }
    sync_cube();
    out[64usize + lane] = smax[warp * 16usize];
}

#[cube(launch_unchecked)]
fn h_mutate_writeback(mem: &mut [f32], out: &mut [f32]) {
    let mut ss = Shared::<[f32]>::new_aligned_slice(64usize, 16usize);
    let i = UNIT_POS_X as usize;
    ss[i] = 1.0f32;
    sync_cube();
    let mut s = ss[i] * 0.5f32;
    if s > 0.1f32 {
        s = -1.0e30f32;
    }
    ss[i] = s;
    out[i] = s;
}

#[cube(launch_unchecked)]
fn i_copyfix(mem: &mut [f32], out: &mut [f32]) {
    let mut smax = Shared::<[f32]>::new_aligned_slice(16usize, 16usize);
    let i = UNIT_POS_X as usize;
    smax[i % 16usize] = 1.0f32;
    sync_cube();
    let mut m_new = smax[i % 16usize];
    let m_old = smax[i % 16usize];
    let mut fac = 1.0f32;
    if 3.0f32 > m_old {
        m_new = 3.0f32;
        fac = (m_old - m_new).exp();
    }
    smax[i % 16usize] = m_new;
    out[i] = fac;
}

#[cube(launch_unchecked)]
fn j_comptime(out: &mut [f32], seq: usize, d: usize, #[comptime] qtile: usize) {
    let q0 = CUBE_POS_X as usize * qtile;
    let jend = q0 + qtile;
    let tid = UNIT_POS_X as usize;
    let threads = (qtile / 16usize) * 32usize;
    let mut i = tid;
    while i < qtile * d {
        out[i % seq] = 1.0f32;
        i += threads;
    }
    out[tid] = jend as f32;
}

#[cube(launch_unchecked)]
fn l1_cond_to_shared(out: &mut [f32]) {
    let mut sf = Shared::<[f32]>::new_aligned_slice(16usize, 16usize);
    let mut smax = Shared::<[f32]>::new_aligned_slice(16usize, 16usize);
    let i = UNIT_POS_X as usize;
    smax[i % 16usize] = 1.0f32;
    sync_cube();
    let mut m_new = smax[i % 16usize];
    let m_old = smax[i % 16usize];
    let mut fac = 1.0f32;
    if 3.0f32 > m_old {
        m_new = 3.0f32;
        fac = (m_old - m_new).exp();
    }
    sf[i % 16usize] = fac;
    smax[i % 16usize] = m_new;
    out[i] = sf[i % 16usize];
}

#[cube(launch_unchecked)]
fn l2_loop_comptime(out: &mut [f32], seq: usize, #[comptime] qtile: usize) {
    let q0 = CUBE_POS_X as usize * qtile;
    let jend = q0 + qtile;
    let mut j0 = 0usize;
    while j0 < jend {
        let mut i = UNIT_POS_X as usize;
        while i < qtile {
            out[i % seq] = j0 as f32;
            i += 128usize;
        }
        j0 += 16usize;
    }
}

#[cube(launch_unchecked)]
fn l3_cast_to_shared(out: &mut [f32]) {
    let mut ss = Shared::<[f32]>::new_aligned_slice(64usize, 16usize);
    let mut sp = Shared::<[f16]>::new_aligned_slice(64usize, 16usize);
    let i = UNIT_POS_X as usize;
    ss[i] = 1.0f32;
    sync_cube();
    let p = (ss[i] - 0.5f32).exp();
    sp[i] = f16::cast_from(p);
    sync_cube();
    out[i] = f32::cast_from(sp[i]) + p;
}

#[cube(launch_unchecked)]
fn l4_div_two_shared(out: &mut [f32], seq: usize, d: usize, #[comptime] qtile: usize) {
    let mut so = Shared::<[f32]>::new_aligned_slice(3072usize, 16usize);
    let mut sl = Shared::<[f32]>::new_aligned_slice(64usize, 16usize);
    let q0 = CUBE_POS_X as usize * qtile;
    let tid = UNIT_POS_X as usize;
    so[tid] = 1.0f32;
    sl[tid % 64usize] = 2.0f32;
    sync_cube();
    let mut i = tid;
    while i < qtile * d {
        let row = i / d;
        let gq = q0 + row;
        if gq < seq {
            out[(gq * d) + (i % d)] = so[i] / sl[row];
        }
        i += 128usize;
    }
}

#[cube(launch_unchecked)]
fn m1_or_cond(out: &mut [f32], seq: usize, j0: usize) {
    let mut ss = Shared::<[f32]>::new_aligned_slice(256usize, 16usize);
    let i = UNIT_POS_X as usize;
    ss[i] = 1.0f32;
    sync_cube();
    let gj = j0 + i;
    let mut s = ss[i] * 0.5f32;
    if gj > i || gj >= seq {
        s = -1.0e30f32;
    }
    ss[i] = s;
    out[i] = s;
}

#[cube(launch_unchecked)]
fn m2_fac(out: &mut [f32]) {
    let mut smax = Shared::<[f32]>::new_aligned_slice(64usize, 16usize);
    let i = UNIT_POS_X as usize;
    let mut rowmax = -1.0e30f32;
    let mut c = 0usize;
    while c < 4usize {
        rowmax = max(rowmax, c as f32);
        c += 1usize;
    }
    let mut fac = 1.0f32;
    if rowmax > smax[i % 64usize] {
        fac = (smax[i % 64usize] - rowmax).exp();
        smax[i % 64usize] = rowmax;
    }
    out[i] = fac;
}

#[cube(launch_unchecked)]
fn m3_p(out: &mut [f32]) {
    let mut ss = Shared::<[f32]>::new_aligned_slice(256usize, 16usize);
    let mut sp = Shared::<[f16]>::new_aligned_slice(256usize, 16usize);
    let mut smax = Shared::<[f32]>::new_aligned_slice(64usize, 16usize);
    let i = UNIT_POS_X as usize;
    ss[i] = 1.0f32;
    let mut sum = 0.0f32;
    let p = (ss[i] - smax[i % 64usize]).exp();
    sum += p;
    sp[i] = f16::cast_from(p);
    out[i] = sum + f32::cast_from(sp[i]);
}

#[cube(launch_unchecked)]
fn m4_sl(out: &mut [f32]) {
    let mut sl = Shared::<[f32]>::new_aligned_slice(64usize, 16usize);
    let mut sfac = Shared::<[f32]>::new_aligned_slice(64usize, 16usize);
    let i = UNIT_POS_X as usize;
    let mut fac = 2.0f32;
    let mut sum = 3.0f32;
    sl[i % 64usize] = sl[i % 64usize] * fac + sum;
    sfac[i % 64usize] = fac;
    out[i] = sfac[i % 64usize];
}
