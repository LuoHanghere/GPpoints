import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os

# Set style for publication quality plots
plt.rcParams['axes.unicode_minus'] = False    # Fix minus sign display
plt.style.use('seaborn-v0_8-white')

# Output directory
output_dir = r"e:\LH\work\Thecode\point\src\SimpleExampleComplete\images"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def save_plot(filename):
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Saved {filepath}")

# 1. Normal Distribution (Wide for weak info)
plt.figure(figsize=(8, 6))
x = np.linspace(-10, 10, 1000)
# Vary mu and sigma: (mu, sigma)
params = [(0, 1), (0, 2), (0, 5), (-2, 1)]
for mu, sigma in params:
    y = stats.norm.pdf(x, mu, sigma)
    plt.plot(x, y, label=rf'$\mu={mu}, \sigma={sigma}$')
plt.title('Normal Distribution')
plt.xlabel('x')
plt.ylabel('PDF')
plt.legend()
save_plot('normal_distribution.png')
plt.close()

# 2. Student's t-distribution
plt.figure(figsize=(8, 6))
x = np.linspace(-10, 10, 1000)
nus = [1, 2, 5, 30] # degrees of freedom
mu = 0
sigma = 1
for nu in nus:
    # scipy t location and scale are loc and scale
    y = stats.t.pdf(x, df=nu, loc=mu, scale=sigma)
    label = rf'Cauchy ($\nu=1$)' if nu == 1 else rf'$\nu={nu}$'
    plt.plot(x, y, label=label)
# Add standard normal for comparison
plt.plot(x, stats.norm.pdf(x, 0, 1), 'k--', alpha=0.5, label=r'Normal ($\nu=\infty$)')
plt.title('Student\'s t-distribution')
plt.xlabel('x')
plt.ylabel('PDF')
plt.legend()
save_plot('student_t_distribution.png')
plt.close()

# 3. Half-Cauchy Distribution
plt.figure(figsize=(8, 6))
x = np.linspace(0, 10, 1000)
gammas = [1, 2, 5]
for gamma in gammas:
    # Half-cauchy in scipy is halfcauchy(loc=0, scale=gamma)
    y = stats.halfcauchy.pdf(x, loc=0, scale=gamma)
    plt.plot(x, y, label=rf'$\gamma={gamma}$')
plt.title('Half-Cauchy Distribution')
plt.xlabel(r'$\sigma$')
plt.ylabel('PDF')
plt.legend()
save_plot('half_cauchy_distribution.png')
plt.close()

# 4. Gamma Distribution
plt.figure(figsize=(8, 6))
x = np.linspace(0, 10, 1000)
# Text says: small shape parameter alpha for weak info
params = [(1, 1), (2, 1), (2, 2), (0.5, 1)] # (alpha, beta) where beta is rate (inverse scale)
# Note: scipy gamma uses a (shape) and scale=1/beta
for alpha, beta in params:
    scale = 1/beta
    y = stats.gamma.pdf(x, a=alpha, scale=scale)
    plt.plot(x, y, label=rf'$\alpha={alpha}, \beta={beta}$')
plt.title('Gamma Distribution')
plt.xlabel('u')
plt.ylabel('PDF')
plt.ylim(0, 1.5) # Limit y-axis as alpha < 1 goes to infinity at 0
plt.legend()
save_plot('gamma_distribution.png')
plt.close()

# 5. Laplace Distribution
plt.figure(figsize=(8, 6))
x = np.linspace(-10, 10, 1000)
# Vary mu and b: (mu, b)
params = [(0, 1), (0, 2), (-2, 1), (2, 0.5)]
for mu, b in params:
    y = stats.laplace.pdf(x, loc=mu, scale=b)
    plt.plot(x, y, label=rf'$\mu={mu}, b={b}$')
plt.title('Laplace Distribution')
plt.xlabel('u')
plt.ylabel('PDF')
plt.legend()
save_plot('laplace_distribution.png')
plt.close()

# Combined comparison: Normal vs Laplace vs t (Location priors)
plt.figure(figsize=(8, 6))
x = np.linspace(-6, 6, 1000)
plt.plot(x, stats.norm.pdf(x, 0, 1), label=r'Normal ($\sigma=1$)', linewidth=2)
plt.plot(x, stats.laplace.pdf(x, 0, 1/np.sqrt(2)), label=r'Laplace (same var)', linewidth=2)
plt.plot(x, stats.t.pdf(x, df=1, loc=0, scale=1), label=r'Cauchy (t, $\nu=1$)', linewidth=2)
plt.title('Comparison of Location Priors')
plt.xlabel('u')
plt.ylabel('PDF')
plt.legend()
save_plot('location_priors_comparison.png')
plt.close()
