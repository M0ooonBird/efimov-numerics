# Efimov numerics

Numerical calculations for *Logarithmic structure of the Efimov function and universal relations at the three-atom threshold* by Zipeng Wang.

The code solves the zero-range three-boson problem on both sides of the three-atom threshold. It extracts the angular expansion of $\Delta$ through twelfth order and compares independent calculations of resonance widths and bound-state contacts. Each workflow generates its input data from source.

## Quick start

Run the commands from the directory containing `run.py`. The reference environment uses Python 3.10.6, NumPy 2.2.6, SciPy 1.15.3 and mpmath 1.3.0.

```sh
python -m pip install -r requirements.txt
python run.py demo
```

The demo evaluates the real bound branch by principal-value quadrature and with two fixed-angle Skorniakov–Ter-Martirosian (STM) grids. At unitarity, $\Delta(-\pi/2)=0$. At the three-atom threshold, $\Delta(-\pi)\simeq-0.82619948$. The quadrature approximates this endpoint at $\theta=10^{-7}$ rad.

The quadrature command takes $\xi/\pi$. The fast matched approximation in `analysis/efimov_delta.py` uses radians and requires only the Python standard library.

```sh
python analysis/delta_example.py --xi-pi -0.75 -0.5 -0.3333333333333333
python analysis/efimov_delta.py
```

- For $-\pi\leq\xi\leq-\pi/4$, call `delta(xi)`. Near the atom-dimer cusp, this function computes the gap $-\pi/4-\xi$ directly to preserve small distances from the endpoint.
- If $\theta=\xi+\pi$ is already known, use `delta_from_theta(theta)`. Near the three-atom threshold, `phase_change(theta)` returns $\Delta(-\pi+\theta)-\Delta(-\pi)$ without subtracting two nearly equal phases.

## Reproduce the paper

```sh
python run.py tables
python run.py all --list
```

`tables` runs `threshold`, `angles` and `poles` for Tables I–III. Use `--list` with any workflow to inspect its commands without running them. For a complete calculation, `python run.py all` runs all ten workflows in 31 steps, including the three table workflows. Shared steps run once per invocation. For example, `python run.py poles contours` computes the fine grid only once.

| Command | Calculation | Where to look |
|---|---|---|
| `python run.py demo` | Principal-value integral and two STM resolutions | Sec. II, Supplemental Secs. S4.A and S7.A, `delta_example.log` and `radial_demo.log` |
| `python run.py threshold` | Two high-precision STM spectra, weighted fits, Mellin moments and leading logarithms | Table I, Supplemental Secs. S3.D, S3.F, S4.B and S4.D, Table S3, `threshold-coefficients.csv` |
| `python run.py angles` | Fixed-angle spectra, published parametrizations and first tolerance crossings | Table II, Supplemental Secs. S4.A and S4.F, Tables S5–S6, `compare_threshold_fits.log` and `range_check.log` |
| `python run.py poles` | Three regulator grids, outgoing poles and implicit derivatives on the bound side | Table III, Supplemental Secs. S5.B and S5.D, Table S9, `table_iii.log` and `check.log` |
| `python run.py contours` | Continuation along complex detuning arcs and the cutoff comparison | Supplemental Sec. S5.C and Table S8, `track_poles.log` and `track_poles_--cutoff.log` |
| `python run.py eighth` | Lower-order fits and the odd-power tests | Supplemental Sec. S4.C and Table S2, `eighth_fit.log` and `eighth_fit_--odd-only.log` |
| `python run.py global` | STM grids, Fredholm quadrature, conformal expansion and the atom-dimer cusp | Supplemental Secs. S7.B–S7.D and Table S12, `global-errors.txt`, `degree-errors.txt` and `edge_check.log` |
| `python run.py singularities` | Outgoing angular pole and the separate crossing at fixed logarithm | Supplemental Secs. S6.B, S6.D and S7.B, `angular_pole_--ultra.log` and `angular_diagnostics_--fixed.log` |
| `python run.py modes` | Mode transfer, Cauchy coefficients and contour tests | Supplemental Secs. S6.C–S6.D, `partial-*.txt`, `large-order.txt` and `*-scan.txt` |
| `python run.py kernel` | Integral identities, diagonal evolution and the Jacobi continued fraction | Supplemental Sec. S7.E, `integrability_checks.log` and `jacobi_phase.log` |

`run.py` writes data and per-step logs to `results/`. It sends both standard output and standard error to the terminal and the corresponding log. Elapsed times and exit codes appear in the terminal. A failed step stops the workflow. Rerunning a step replaces files of the same name. The eighth- and twelfth-order spectrum generators write `.txt.part` files and replace the final spectra only after completing the grid. Avoid simultaneous writers to the same files.

### Refit existing data

After `python run.py poles`, this command reads the six `pole-*.txt` and `bound-*.txt` files and reproduces Table III with NumPy alone.

```sh
python analysis/table_iii.py
```

After `python run.py threshold`, the two commands below refit the spectra and regenerate `threshold-coefficients.csv` without recomputing either spectrum. For the fixed-data comparison in Supplemental Table S4, see Supplemental Secs. S4.B and S4.D.

```sh
python analysis/twelfth_fit.py
python analysis/rapidity_normalization.py --transfer
```

## Reading the results

- **Angular coefficients.** Each row of `threshold-coefficients.csv` multiplies $\theta^p(\ln\theta)^k$ with $\theta=\xi+\pi$ in radians. The `analytic` column evaluates $c_2$ and the five highest logarithms independently. The remaining 15 entries in that column are blank. All 21 coefficients float in each of the four spectral fits. For example, `fit8_5_65` uses branch 8 and the zero-based slice `[5:65]`. The extra digits facilitate comparisons between windows.
- **Energy scales.** Use $L=|a_-|$ and $E_L=\hbar^2/(mL^2)$. In `bound-*.txt`, the columns are $\epsilon=\ln(|a|/L)$, $b=-E_3/E_L$, its first and second derivatives with respect to $\epsilon$, $L\mathcal C_2$, $L^2\mathcal C_3$ and $\chi=d(L\mathcal C_2)/d\epsilon$. In `pole-*.txt`, they are $\delta=-\epsilon$, $E_{\rm res}/E_L$ and the full width $\Gamma/E_L$.
- **Table III.** The central fit uses the nearest 11 pole and 25 bound points. The three grids give $W_0\simeq10.76599$ and $K\simeq86.12792$. The ratios $K/W_0$ and $K_1/W_1$ approach 8 and 12. The prediction row uses the angular coefficients of the article. The STM solver in `solve.py` determines the energies independently.

## Precision and numerical checks

`analysis/log_spectrum.py` implements the common log-grid solver. It forms the kernel in decimal arithmetic, then uses scaled integers for the matrix, eigenvector, residual products and final Rayleigh numerator. It prepares a double-precision copy of the finite-binding kernel once per grid for preconditioning. Both matrices use the same row and column offsets as the binding momentum changes.

| Workflow | Decimal digits for kernel | Integer scale | Decimal digits for spectrum input and QR fit |
|---|---:|---:|---:|
| `eighth` | 67 | $10^{92}$ | 96 |
| `threshold` | 104 | $10^{130}$ | 150 |

The two calculations set their working precision locally. `run.py` executes each step in a separate Python process with one BLAS thread. Keep this isolation when combining high-precision calculations because mpmath precision is shared within a process. Leave Python assertions enabled. The largest spectra and mode calculations can take several minutes. To inspect the branch, spacing and stride used for a spectrum, run `python run.py threshold --list` or `python run.py eighth --list`.

### Regression tests

```sh
python -B -m unittest discover -s tests -v
```

Ten tests run without generated data. Five more use outputs from `threshold`, `angles`, `poles`, `global` and `modes`. Missing inputs cause the corresponding tests to be skipped. To run all 15 tests from scratch, run `python run.py all` first, then invoke the test command separately.

### Checks within the workflows

**Table III.** After validating the input grids, `table_iii.py` and `check.py` fit the widths and responses independently. They check all nine combinations of regulator grid and fit window. Checking the coefficients separately catches shifts that can cancel in a ratio.

| Quantity | Reference | Absolute tolerance |
|---|---|---|
| $W_0,W_1,W_2$ | Angular prediction | $10^{-5},0.05,0.3$, respectively |
| $K,K_1$ | Angular prediction | $10^{-5},5$, respectively |
| $K/W_0$ | 8 | $10^{-5}$ |
| $K_1/W_1$ | 12 | 0.01 for (11, 25), 0.06 for (9, 21) and (13, 27) |

These tolerances detect regressions after fitting and carry no statistical interpretation. Window pairs count the pole and bound points nearest threshold, in that order. For other detunings or windows, call `fit_width` and `fit_response` directly.

**Global phase.** At 191 angles, `global_checks.py` compares a second STM branch, the direct Fredholm calculation, the degree-16 approximation and the matched phase with the branch-9 STM phase. Their absolute tolerances are $5\times10^{-11}$, $2\times10^{-11}$, $10^{-10}$ and $2\times10^{-10}$ rad, respectively. At six additional points near the atom-dimer cusp, `edge_check.py` checks both `delta(xi)` and `delta_from_theta(theta)` against the order-18 STM and Fredholm solutions to $2\times10^{-10}$ rad. It checks the two reference solutions against each other to $5\times10^{-12}$ rad. These sampled errors give no uniform bound.

**Continuation.** For consecutive evaluations at the same complex angle and integration tolerance, `phase_transfer.py` reuses the monodromy and exterior solutions and evaluates the determinants for each prescribed logarithm. SciPy may report matrix-logarithm residuals of order $10^{-13}$. Assess convergence separately by varying the grid and mode count.

Additional standalone calculations include `analysis/threshold_stm.py` for the real-rapidity solution, `analysis/spectrum.py` for a full sharp-cutoff grid, and `analysis/phase_roots.py` and `analysis/phase_sheet.py` for continuation tests. `analysis/angular_certificate.py` checks finite interval inequalities for the angular pole. The continuum error requires a separate estimate.

## 中文快速说明

在包含 `run.py` 的目录运行以下命令。程序会自行生成所需数据。

```sh
python -m pip install -r requirements.txt
python run.py demo
```

- `python run.py threshold` 生成高精度能谱，拟合十二阶展开。表 I 的结果见 `results/threshold-coefficients.csv`。
- `python run.py angles` 复现表 II 和补充材料表 S5、S6 的角度精度比较，计算方法见 S4.A 和 S4.F。
- `python run.py poles` 独立求解共振极点和束缚态能量导数，复现表 III。已有数据可用 `python analysis/table_iii.py` 直接重拟合。
- `python run.py tables` 依次完成上述三项。`python run.py all --list` 列出全部 31 个步骤，去掉 `--list` 即可执行。
- `python -B -m unittest discover -s tests -v` 运行测试。其中 10 项无需计算数据，另 5 项会在缺少相应输入时跳过。执行完 `python run.py all` 后再运行测试，可覆盖全部 15 项。

数据和日志保存在 `results/`，重复计算会覆盖同名文件。请勿同时向同一个谱文件写入数据。回归检查在拟合后进行，容差仅用于核对指定网格和窗口下的计算结果。
