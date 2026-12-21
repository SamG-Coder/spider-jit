//! A small x86-64 encoder: just the instructions the JIT uses, with labels and patching.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum R {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum X {
    X0 = 0,
    X1 = 1,
}

/// `[base + disp]`
#[derive(Clone, Copy, Debug)]
pub struct Mem(pub R, pub i32);

/// Integer operations by their `op r, r/m` opcode.
#[derive(Clone, Copy)]
pub enum Alu {
    Add = 0x03,
    Or = 0x0B,
    And = 0x23,
    Sub = 0x2B,
    Xor = 0x33,
    Cmp = 0x3B,
}

/// Scalar double operations by their second opcode byte.
#[derive(Clone, Copy)]
pub enum Sse {
    Sqrt = 0x51,
    Add = 0x58,
    Mul = 0x59,
    Sub = 0x5C,
    Min = 0x5D,
    Div = 0x5E,
    Max = 0x5F,
}

/// Condition codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cc {
    O = 0x0,
    Ae = 0x3,
    E = 0x4,
    Ne = 0x5,
    A = 0x7,
    B = 0x2,
    Be = 0x6,
    S = 0x8,
    P = 0xA,
    Np = 0xB,
    L = 0xC,
    Ge = 0xD,
    Le = 0xE,
    G = 0xF,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(pub usize);

#[derive(Default)]
pub struct Asm {
    pub code: Vec<u8>,
    labels: Vec<Option<usize>>,
    /// Positions of 32-bit relative offsets waiting for their label.
    fixups: Vec<(usize, Label)>,
}

impl Asm {
    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }
    pub fn bind(&mut self, l: Label) {
        debug_assert!(self.labels[l.0].is_none());
        self.labels[l.0] = Some(self.code.len());
    }
    pub fn offset(&self, l: Label) -> usize {
        self.labels[l.0].expect("label was never bound")
    }
    fn b(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }
    fn d(&mut self, v: i32) {
        self.b(&v.to_le_bytes());
    }
    fn rex(&mut self, w: bool, reg: u8, base: u8) {
        let v = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | (base >> 3);
        if v != 0x40 {
            self.b(&[v]);
        }
    }
    fn mem(&mut self, reg: u8, m: Mem) {
        let base = m.0 as u8;
        let small = i8::try_from(m.1).is_ok();
        self.b(&[(if small { 0x40 } else { 0x80 }) | (reg & 7) << 3 | (base & 7)]);
        if base & 7 == 4 {
            self.b(&[0x24]);
        }
        if small {
            self.b(&[m.1 as i8 as u8]);
        } else {
            self.d(m.1);
        }
    }
    fn regs(&mut self, reg: u8, rm: u8) {
        self.b(&[0xC0 | (reg & 7) << 3 | (rm & 7)]);
    }

    pub fn mov_imm(&mut self, r: R, v: u64) {
        let n = r as u8;
        if v == 0 {
            self.rex(false, n, n);
            self.b(&[0x33]);
            self.regs(n, n);
        } else if v <= u32::MAX as u64 {
            self.rex(false, 0, n);
            self.b(&[0xB8 | (n & 7)]);
            self.b(&(v as u32).to_le_bytes());
        } else {
            self.rex(true, 0, n);
            self.b(&[0xB8 | (n & 7)]);
            self.b(&v.to_le_bytes());
        }
    }
    pub fn mov(&mut self, d: R, s: R) {
        self.rex(true, d as u8, s as u8);
        self.b(&[0x8B]);
        self.regs(d as u8, s as u8);
    }
    pub fn load(&mut self, d: R, m: Mem) {
        self.rex(true, d as u8, m.0 as u8);
        self.b(&[0x8B]);
        self.mem(d as u8, m);
    }
    pub fn store(&mut self, m: Mem, s: R) {
        self.rex(true, s as u8, m.0 as u8);
        self.b(&[0x89]);
        self.mem(s as u8, m);
    }
    /// The immediate is sign-extended to 64 bits.
    pub fn store_imm(&mut self, m: Mem, v: i32) {
        self.rex(true, 0, m.0 as u8);
        self.b(&[0xC7]);
        self.mem(0, m);
        self.d(v);
    }
    pub fn lea(&mut self, d: R, m: Mem) {
        self.rex(true, d as u8, m.0 as u8);
        self.b(&[0x8D]);
        self.mem(d as u8, m);
    }
    /// `mov d, [base + index*8 + disp]` for the low eight registers.
    pub fn load_indexed(&mut self, d: R, base: R, index: R, disp: i8) {
        debug_assert!((d as u8) < 8 && (base as u8) < 8 && (index as u8) < 8 && index != R::Rsp);
        self.b(&[0x48, 0x8B, 0x44 | (d as u8) << 3, 0xC0 | (index as u8) << 3 | base as u8, disp as u8]);
    }
    pub fn alu(&mut self, op: Alu, d: R, s: R) {
        self.rex(true, d as u8, s as u8);
        self.b(&[op as u8]);
        self.regs(d as u8, s as u8);
    }
    pub fn alu_mem(&mut self, op: Alu, d: R, m: Mem) {
        self.rex(true, d as u8, m.0 as u8);
        self.b(&[op as u8]);
        self.mem(d as u8, m);
    }
    pub fn alu_imm(&mut self, op: Alu, d: R, v: i32) {
        self.rex(true, 0, d as u8);
        self.b(&[0x81]);
        // The /digit for `op r/m, imm32` is the opcode's middle bits.
        self.regs((op as u8) >> 3, d as u8);
        self.d(v);
    }
    /// `op qword [m], imm8`
    pub fn alu_mem_imm(&mut self, op: Alu, m: Mem, v: i8) {
        self.rex(true, 0, m.0 as u8);
        self.b(&[0x83]);
        self.mem((op as u8) >> 3, m);
        self.b(&[v as u8]);
    }
    pub fn imul(&mut self, d: R, s: R) {
        self.rex(true, d as u8, s as u8);
        self.b(&[0x0F, 0xAF]);
        self.regs(d as u8, s as u8);
    }
    pub fn neg(&mut self, r: R) {
        self.rex(true, 0, r as u8);
        self.b(&[0xF7]);
        self.regs(3, r as u8);
    }
    /// `al = condition`, then widened to the whole of rax.
    pub fn set_rax(&mut self, cc: Cc) {
        self.b(&[0x0F, 0x90 | cc as u8, 0xC0, 0x0F, 0xB6, 0xC0]);
    }
    /// As `set_rax`, for rcx.
    pub fn set_rcx(&mut self, cc: Cc) {
        self.b(&[0x0F, 0x90 | cc as u8, 0xC1, 0x0F, 0xB6, 0xC9]);
    }
    pub fn test_rax(&mut self) {
        self.b(&[0x48, 0x85, 0xC0]);
    }
    pub fn cmov(&mut self, cc: Cc, d: R, s: R) {
        self.rex(true, d as u8, s as u8);
        self.b(&[0x0F, 0x40 | cc as u8]);
        self.regs(d as u8, s as u8);
    }

    pub fn jmp(&mut self, l: Label) {
        self.b(&[0xE9]);
        self.fix(l);
    }
    pub fn jcc(&mut self, cc: Cc, l: Label) {
        self.b(&[0x0F, 0x80 | cc as u8]);
        self.fix(l);
    }
    pub fn call(&mut self, l: Label) {
        self.b(&[0xE8]);
        self.fix(l);
    }
    fn fix(&mut self, l: Label) {
        self.fixups.push((self.code.len(), l));
        self.d(0);
    }
    pub fn call_rax(&mut self) {
        self.b(&[0xFF, 0xD0]);
    }
    pub fn ret(&mut self) {
        self.b(&[0xC3]);
    }
    pub fn push(&mut self, r: R) {
        self.b(&[0x50 | r as u8]);
    }
    pub fn pop(&mut self, r: R) {
        self.b(&[0x58 | r as u8]);
    }
    /// Touches a stack page so Windows commits it.
    pub fn touch_stack(&mut self) {
        self.b(&[0x48, 0x85, 0x04, 0x24]); // test [rsp], rax
    }

    pub fn loadf(&mut self, d: X, m: Mem) {
        self.b(&[0xF2]);
        self.rex(false, d as u8, m.0 as u8);
        self.b(&[0x0F, 0x10]);
        self.mem(d as u8, m);
    }
    pub fn storef(&mut self, m: Mem, s: X) {
        self.b(&[0xF2]);
        self.rex(false, s as u8, m.0 as u8);
        self.b(&[0x0F, 0x11]);
        self.mem(s as u8, m);
    }
    pub fn movf(&mut self, d: X, s: X) {
        self.b(&[0x66, 0x0F, 0x28]);
        self.regs(d as u8, s as u8);
    }
    pub fn sse(&mut self, op: Sse, d: X, s: X) {
        self.b(&[0xF2, 0x0F, op as u8]);
        self.regs(d as u8, s as u8);
    }
    pub fn sse_mem(&mut self, op: Sse, d: X, m: Mem) {
        self.b(&[0xF2]);
        self.rex(false, d as u8, m.0 as u8);
        self.b(&[0x0F, op as u8]);
        self.mem(d as u8, m);
    }
    /// Unordered compare: sets A/AE/E/P like an unsigned integer compare, P for NaN.
    pub fn ucomi(&mut self, a: X, b: X) {
        self.b(&[0x66, 0x0F, 0x2E]);
        self.regs(a as u8, b as u8);
    }
    pub fn zero(&mut self, x: X) {
        self.b(&[0x66, 0x0F, 0x57]);
        self.regs(x as u8, x as u8);
    }
    pub fn bits_to_x(&mut self, d: X, s: R) {
        self.b(&[0x66]);
        self.rex(true, d as u8, s as u8);
        self.b(&[0x0F, 0x6E]);
        self.regs(d as u8, s as u8);
    }
    pub fn x_to_bits(&mut self, d: R, s: X) {
        self.b(&[0x66]);
        self.rex(true, s as u8, d as u8);
        self.b(&[0x0F, 0x7E]);
        self.regs(s as u8, d as u8);
    }
    /// 64-bit integer to double.
    pub fn int_to_x(&mut self, d: X, s: R) {
        self.b(&[0xF2]);
        self.rex(true, d as u8, s as u8);
        self.b(&[0x0F, 0x2A]);
        self.regs(d as u8, s as u8);
    }

    pub fn finish(mut self) -> (Vec<u8>, Vec<Option<usize>>) {
        for (at, l) in &self.fixups {
            let target = self.labels[l.0].expect("jump to a label that was never bound");
            let rel = target as i64 - (*at as i64 + 4);
            self.code[*at..*at + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }
        (self.code, self.labels)
    }
}

/// Machine code in memory that is executable and no longer writable.
pub struct ExecMem {
    ptr: *mut u8,
    pub len: usize,
}

unsafe impl Send for ExecMem {}
unsafe impl Sync for ExecMem {}

#[cfg(windows)]
mod os {
    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(a: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
        fn VirtualProtect(a: *mut u8, size: usize, protect: u32, old: *mut u32) -> i32;
        fn VirtualFree(a: *mut u8, size: usize, kind: u32) -> i32;
    }
    pub unsafe fn alloc(size: usize) -> *mut u8 {
        VirtualAlloc(std::ptr::null_mut(), size, 0x3000, 0x04) // commit + reserve, read-write
    }
    pub unsafe fn seal(p: *mut u8, size: usize) -> bool {
        let mut old = 0;
        VirtualProtect(p, size, 0x20, &mut old) != 0 // execute-read
    }
    pub unsafe fn free(p: *mut u8, _size: usize) {
        VirtualFree(p, 0, 0x8000);
    }
}

#[cfg(unix)]
mod os {
    extern "C" {
        fn mmap(a: *mut u8, size: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn mprotect(a: *mut u8, size: usize, prot: i32) -> i32;
        fn munmap(a: *mut u8, size: usize) -> i32;
    }
    #[cfg(target_os = "macos")]
    const ANON: i32 = 0x1000;
    #[cfg(not(target_os = "macos"))]
    const ANON: i32 = 0x20;
    pub unsafe fn alloc(size: usize) -> *mut u8 {
        let p = mmap(std::ptr::null_mut(), size, 3, 2 | ANON, -1, 0);
        if p as isize == -1 {
            std::ptr::null_mut()
        } else {
            p
        }
    }
    pub unsafe fn seal(p: *mut u8, size: usize) -> bool {
        mprotect(p, size, 5) == 0
    }
    pub unsafe fn free(p: *mut u8, size: usize) {
        munmap(p, size);
    }
}

impl ExecMem {
    pub fn new(code: &[u8]) -> Result<ExecMem, String> {
        unsafe {
            let ptr = os::alloc(code.len().max(1));
            if ptr.is_null() {
                return Err("the system refused memory for generated code".into());
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
            let mem = ExecMem { ptr, len: code.len() };
            if !os::seal(ptr, code.len().max(1)) {
                return Err("the system refused to make generated code executable".into());
            }
            Ok(mem)
        }
    }
    pub fn at(&self, offset: usize) -> *const u8 {
        assert!(offset < self.len);
        unsafe { self.ptr.add(offset) }
    }
}

impl Drop for ExecMem {
    fn drop(&mut self) {
        unsafe { os::free(self.ptr, self.len.max(1)) }
    }
}
