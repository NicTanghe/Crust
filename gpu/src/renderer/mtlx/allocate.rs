//! Host-side CSE, last-use allocation and deferred literal loads.
//! Shader outputs stay live until the closure tree has consumed them.
use super::{program::*, *};
use std::collections::HashMap;

fn operands(op: &Instruction) -> usize {
    match op.kind {
        UV | CONSTANT | POSITION | NORMAL | VIEW => 0,
        IMAGE => op.aux as usize,
        UNARY | EXTRACT | CONVERT => 1,
        BINARY | DOT | LUMA | COMBINE2 | INVERT | NORMAL_MAP => 2,
        MIX_VALUE | CLAMP | CONTRAST | COMBINE3 | SMOOTH => 3,
        SELECT => 4,
        REMAP => 5,
        _ => unreachable!(),
    }
}

impl Atlas {
    pub(super) fn allocate(
        &mut self,
        code: Vec<Instruction>,
        roots: &[u32],
    ) -> (u32, u32, Vec<u32>) {
        let first = self.code.len() as u32;
        let mut unique = HashMap::new();
        let mut canonical = Vec::new();
        let mut ops = Vec::new();
        for mut op in code {
            let count = operands(&op);
            for s in &mut op.args[..count] {
                *s = canonical[*s as usize];
            }
            let key = (
                op.kind,
                op.args,
                op.data.0.map(f32::to_bits),
                op.lanes,
                op.input_lanes,
                op.aux,
            );
            let id = *unique.entry(key).or_insert_with(|| {
                let id = ops.len() as u32;
                ops.push(op);
                id
            });
            canonical.push(id);
        }
        let mut last = vec![0; ops.len()];
        for &root in roots {
            last[canonical[root as usize] as usize] = usize::MAX;
        }
        for (i, op) in ops.iter().enumerate().rev() {
            if last[i] == 0 {
                continue;
            }
            for &arg in &op.args[..operands(op)] {
                last[arg as usize] = last[arg as usize].max(i);
            }
        }
        let mut registers = vec![u32::MAX; ops.len()];
        let mut free = Vec::new();
        let mut peak = 0;
        // Final iteration loads constants referenced only by a closure.
        for i in 0..=ops.len() {
            let end = i == ops.len();
            let mut op = if end { Instruction::default() } else { ops[i] };
            if !end && (op.kind == CONSTANT || last[i] == 0) {
                continue;
            }
            let n = operands(&op);
            let inputs = if end { roots } else { &ops[i].args[..n] };
            let mut release = [0; 5];
            let mut used = 0;
            for (j, &arg) in inputs.iter().enumerate() {
                let id = if end { canonical[arg as usize] } else { arg } as usize;
                if registers[id] == u32::MAX {
                    let mut literal = ops[id];
                    assert_eq!(literal.kind, CONSTANT);
                    literal.dst = free.pop().unwrap_or_else(|| {
                        peak += 1;
                        peak - 1
                    });
                    registers[id] = literal.dst;
                    self.code.push(literal);
                }
                let reg = registers[id];
                if !end {
                    op.args[j] = reg;
                }
                if last[id] == i && !release[..used].contains(&reg) {
                    release[used] = reg;
                    used += 1;
                }
            }
            if !end {
                free.extend_from_slice(&release[..used]);
                op.dst = free.pop().unwrap_or_else(|| {
                    peak += 1;
                    peak - 1
                });
                registers[i] = op.dst;
                self.code.push(op);
            }
        }
        self.peak = self.peak.max(peak);
        let map = canonical
            .into_iter()
            .map(|i| registers[i as usize])
            .collect();
        (first, self.code.len() as u32 - first, map)
    }
}

impl Bindings {
    pub(super) fn visit(&mut self, mut f: impl FnMut(&mut u32)) {
        for r in [
            &mut self.color,
            &mut self.weight,
            &mut self.rough,
            &mut self.normal,
            &mut self.tint,
            &mut self.ior,
            &mut self.rotation,
            &mut self.tangent,
        ] {
            if *r != 0 {
                f(r);
            }
        }
    }
}

#[test]
fn reuses_last_input_and_merges_identical_expressions() {
    let mut atlas = Atlas::default();
    let mut code = vec![
        Instruction {
            kind: POSITION,
            lanes: 3,
            ..Default::default()
        };
        2
    ];
    for i in 1..160 {
        code.push(Instruction {
            kind: UNARY,
            lanes: 3,
            args: [i, 0, 0, 0, 0],
            ..Default::default()
        });
    }
    let (_, count, map) = atlas.allocate(code, &[160, 0]);
    assert_eq!(count, 160);
    assert_eq!(atlas.peak, 2);
    assert_eq!(map[0], map[1]);
    assert_ne!(map[0], map[160]);
}
