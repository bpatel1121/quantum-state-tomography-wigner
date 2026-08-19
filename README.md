# Quantum State Tomography from Wigner Functions

Reconstructing quantum density matrices from Wigner-function measurements by solving a
semidefinite program. Built for the Alice & Bob challenge at
[YQuantum 2025](https://www.yquantum.org/), Yale's 24-hour quantum computing hackathon
(April 2025). The challenge spanned generating Wigner functions for known states,
inverting them to recover density matrices, and handling measurement noise.

> **Team project.** Built by a four-person team (Team ABC). This is my copy of our team
> repository ([bpatel1121/YQuantum-ABCs-2025](https://github.com/bpatel1121/YQuantum-ABCs-2025)),
> mirrored with full commit history so authorship stays visible.

The code is exactly as written during the hackathon — not cleaned up or corrected
afterward, since the point of a 24-hour build is what you got working in 24 hours. The
[Known issues](#known-issues) section below is a later review of what I would fix.

---

## What's here

| Folder | Task | Contents |
|---|---|---|
| `Task1A/` | Generate Wigner functions for known states | Fock, coherent, cat, and displaced-cat state generators, with rendered plots |
| `Task1B/` | **Reconstruct density matrices from Wigner data** | The main body of work — see below |
| `Task1C/` | Noise sensitivity | Adds Gaussian noise at varying σ to the Wigner data and tracks reconstruction fidelity |
| `Part2a/` | Denoise measured Wigner data | Denoising routines applied to experimental data |
| `A&B YQuantum SlideShow.pdf` | Final presentation | |

## Approach — Task 1B

The core problem is quantum state tomography: given Wigner-function samples, recover the
density matrix ρ that produced them. We posed this as a semidefinite program in CVXPY.

Wigner values at displacement α are converted to displaced-parity measurement
probabilities via `p = ½(1 + (π/2)·W(α))`. The density matrix is then solved for directly
under the constraints that make it a physically valid state:

```python
rho = cp.Variable((N, N), complex=True)
constraints = [rho >> 0,              # positive semidefinite
               cp.trace(rho) == 1,    # unit trace
               rho.H == rho]          # Hermitian
prob = cp.Problem(cp.Minimize(loss), constraints)
```

Two things made this tractable inside the time limit. Solves are **batched and
warm-started** — each batch is seeded with the previous batch's density matrix rather
than starting cold — and observables are evaluated with `jax.vmap` across sample points.
Reconstruction is benchmarked against ground-truth states generated with
[Dynamiqs](https://github.com/dynamiqs/dynamiqs) using fidelity and trace distance.

## Results

Reconstruction was benchmarked on three states. Fidelity is
`F(ρ, ρ̃) = (Tr√(√ρ ρ̃ √ρ))²`; trace distance is `½Σ|λᵢ|` over eigenvalues of `ρ − ρ̃`.

| State | Fidelity (as reported in notebook) | Trace distance |
|---|---:|---:|
| Fock (n=1) | 0.280 | 0.723 |
| Coherent (α=2) | 0.327 | 0.727 |
| Cat | 1.064 | 1.003 |

**These numbers are not good, and two of them are not physically possible.** Fidelity and
trace distance are both bounded above by 1 for valid density matrices. The SDP itself is
correctly constrained, so the failure is in the benchmarking code, not the reconstruction
constraints — see below. The honest summary is that the reconstruction pipeline runs
end to end and produces plausible density-matrix structure, but we did not get the
accuracy verified before time ran out.

## Known issues

Found on later review, and left uncorrected so the repository stays a faithful record of
the hackathon build. Each is a real defect; the first two are why the cat-state benchmark
reports a value above the theoretical bound.

1. **`Task1B/MatrixAccuracyTests.py` computes fidelity incorrectly.** The final line is
   `np.real(np.trace(sqrt_intermediate))*2` — multiplying by 2 where the Uhlmann
   definition squares. Should be `**2`. (`Task1C/listCreation.py` and the copy inside
   `Task1B_Final.ipynb` use `**2` correctly, so the repo carries inconsistent definitions.)

2. **The notebook's `fidelity()` discards imaginary components** — it calls `np.real()` on
   both matrices before taking the matrix square root. For a cat state, whose off-diagonal
   coherences are exactly the interesting part, this can break positive semidefiniteness
   and produce the fidelity > 1 seen above. This is the most likely cause of the cat-state
   result.

3. **Hilbert-space truncation is handled inconsistently.** The Fock state is reconstructed
   at dimension 10 and truncated to 5 with a trace renormalization to reduce edge effects;
   the coherent and cat states were not given the same treatment, to save compute time.
   The three benchmarks are therefore not directly comparable.

4. **No tests, no pinned environment.** Reproducing the results requires CVXPY, JAX, and
   Dynamiqs at unspecified versions.

## What I would change

1. Keep complex entries through the fidelity computation, and project the estimate back
   onto the PSD cone before comparing — this is almost certainly the cat-state fix.
2. Collapse the three fidelity definitions into one module with a unit test asserting
   `F(ρ, ρ) == 1` and `F ≤ 1` on randomly generated valid states. A five-line test would
   have caught the 1.064 during the hackathon rather than months later.
3. Apply the same truncate-and-renormalize treatment to all three states so the
   benchmarks are comparable.
4. Pin CVXPY, JAX, and Dynamiqs versions so the results are reproducible.
