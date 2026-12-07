# Third-Party Software Licenses

Our own code in this repository is released under the **MIT License** (see `LICENSE`).
The project depends on the open-source software below. All of it is used as an unmodified library; we do not redistribute any of it in this repository. Install it yourself with `pip install -r requirements-week5.txt`.

| Software | Used for | License | Version checked |
|---|---|---|---|
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Reinforcement learning environment interface (Hopper, Reacher) | MIT | 1.4.0 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Physics simulation behind the Hopper and Reacher environments | Apache-2.0 | 4.0.1 |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | PPO training | MIT | 2.9.2 |
| [PyTorch](https://github.com/pytorch/pytorch) | Neural networks, activations and Fisher computation | BSD-style (PyTorch's own license); the installed package also bundles third-party components under other permissive licenses | 2.15.0 |
| [NumPy](https://github.com/numpy/numpy) | Numerical computing | BSD-3-Clause | 2.5.3 |
| [pandas](https://github.com/pandas-dev/pandas) | Results tables | BSD-3-Clause | 3.0.5 |
| [Matplotlib](https://github.com/matplotlib/matplotlib) | Figures | Matplotlib license (PSF-based, permissive) | 3.11.2 |

The license field of each installed package was read from its own metadata on 2026-12-07. The authoritative text is the `LICENSE` file shipped with each package or in its repository. Anyone who redistributes these libraries must follow their individual terms.

## Papers and ideas

Our experiments build on published research, which we cite in our reports and do not copy: Langosco et al. (2022), Krakovna et al. (2020), Barth et al. (2026), Schulman et al. (2017), Towers et al. (2025), Raffin et al. (2021), and Todorov et al. (2012).
