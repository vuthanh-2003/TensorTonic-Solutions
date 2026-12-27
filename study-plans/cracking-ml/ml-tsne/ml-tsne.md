# Neighborhood probabilities for t-SNE

t-SNE (van der Maaten and Hinton, 2008) is a nonlinear dimensionality reduction technique primarily used for visualization. It is especially good at preserving local structure - points that are close in high dimensions remain close in the embedding.

---

## High-Dimensional Affinities

For each point $i$, define the conditional probability of $j$ being its neighbor:

$$
p_{j|i} = \frac{\exp(-\|x_i - x_j\|^2 / 2\sigma_i^2)}{\sum_{k \neq i} \exp(-\|x_i - x_k\|^2 / 2\sigma_i^2)}
$$

where $\sigma_i$ is set via binary search to achieve a target perplexity. The joint probability is symmetrized: $p_{ij} = (p_{j|i} + p_{i|j}) / 2n$

---

## Perplexity

Suppose two neighbors tie for the smallest distance. Reducing the bandwidth can exclude more distant points but cannot favor one tied neighbor over the other. The limiting probabilities are one half each, so a target perplexity below two is unreachable. This is why the search has a step limit. At the other extreme, a uniform distribution over the other $n-1$ points has perplexity $n-1$.

The exercise uses natural logarithms and compares entropy to the natural logarithm of the target. The equivalent definition below uses base two for both operations.

$$
\text{Perp}(P_i) = 2^{H(P_i)}
$$

where $H(P_i) = -\sum_j p_{j|i} \log_2 p_{j|i}$ is the Shannon entropy. Perplexity roughly controls the effective number of neighbors. Typical values range from 5 to 50.

---

## Low-Dimensional Affinities (Student-t)

In the output space, the Student-t distribution with one degree of freedom (Cauchy) is used:

$$
q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{k \neq l} (1 + \|y_k - y_l\|^2)^{-1}}
$$

The heavy tails of the t-distribution allow nearby points to be faithfully represented while giving distant points more room, alleviating the "crowding problem" of SNE.

---

## Optimization

The KL divergence is minimized using gradient descent with momentum:

$$
\frac{\partial \text{KL}}{\partial y_i} = 4 \sum_{j} (p_{ij} - q_{ij}) (1 + \|y_i - y_j\|^2)^{-1} (y_i - y_j)
$$

Momentum starts at 0.5 and increases to 0.8 after 100 iterations. The initial embedding is sampled from a small Gaussian to break symmetry.

---

## Practical Tips

- **Perplexity**: should be less than the number of points. For small datasets, use small perplexity (2-10)
- **Learning rate**: typical values are 10-1000. Too small causes convergence to poor local minima; too large causes oscillation
- **Iterations**: at least 250-1000 for convergence. More for larger datasets
- **Early exaggeration**: multiplying P by 4 for the first 50 iterations can help form clearer clusters (not required here)

---

## Limitations

- Non-parametric: cannot embed new points without rerunning
- Global structure is not preserved (distances between clusters are meaningless)
- Different initial coordinates can lead to different embeddings because the optimization objective is nonconvex.
- Computationally expensive: $O(n^2)$ for exact implementation. Barnes-Hut approximation reduces to $O(n \log n)$

---

## Common Interview Follow-ups

- **Q: Why Student-t instead of Gaussian in the output space?**
  A: The heavy-tailed t-distribution allows moderate distances in the input space to map to larger distances in the output, alleviating the crowding problem where all clusters collapse together.

- **Q: How is t-SNE different from PCA?**
  A: PCA finds linear directions of high variance. The t-SNE affinity calculation here is deterministic for fixed inputs. A full t-SNE embedding then fits low-dimensional coordinates to neighborhood probabilities. Random initialization can change those coordinates between runs, and distances between distant clusters can be misleading.

- **Q: What is UMAP?**
  A: Uniform Manifold Approximation and Projection builds a weighted graph of nearby points and fits coordinates that reflect those connections. As with t-SNE, check neighborhood quality directly before drawing conclusions from a plot.

---