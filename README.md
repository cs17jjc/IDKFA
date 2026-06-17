# Isolation-Driven K-partition Factor Analysis (IDKFA)

A co-localisation embedding framework designed to characterise multi-scale grouping structure within large datasets.
Given a feature matrix (samples x features), IDKFA asks: What are the reproducible structures that samples form with respect to each other across independent geometric partitions?

## API

---

```
idkfa.kernel(X, n_estimators=200, max_samples=16, random_state=None)
```

From the feature matrix `X`, compute partition assignments for each sample.

Given a feature matrix `X`:
- Randomly subsample `max_samples` points from the matrix to use as Voronoi centres.
- For every sample, store the index of the closest centre.
- Count how many samples were assigned to each centre.
- Repeat `n_estimators` number of times independently.

This returns `KernelResult`:

| Name            | Shape                         | Purpose                                                                                  |
| --------------- | ----------------------------- | ---------------------------------------------------------------------------------------- |
| assignments     | `(N, n_estimators)`           | Voronoi region index per sample per partition.                                           |
| partition_sizes | `(n_estimators, max_samples)` | Sample count contained within a given partition cell.                                    |
| degree          | `(N,)`                        | Average number of samples each sample shares a partition with across all `n_estimators`. |
| n_estimators    | -                             | -                                                                                        |
| max_samples     | -                             | -                                                                                        |

In reality this implementation samples all centres at once, computes the FAISS squared L2 distance to all unique centres for every sample, and then re-indexes this into a per-partition nearest-centre index view.

---

```
idkfa.embed(result, n_components=None, n_oversampling=10, n_iter=4, random_state=42)
```

From the `KernelResult`, compute the co-localisation embedding via randomised truncated SVD.

Given a `KernelResult`:
- Column-centre assignments to remove the average co-localisation signal.
- Normalise with respect to each samples degree to compensate for density variation.
- Apply randomised truncated SVD to find the dominant axes of variation.

> These computations never build the full `(N, n_estimators × max_samples)` one-hot representation or anything that follows from it.

This returns `EmbeddingResult`:

| Name       | Shape               | Purpose                                                    |
| ---------- | ------------------- | ---------------------------------------------------------- |
| embedding  | `(N, n_components)` | Per-sample co-localisation embedding coordinates.          |
| sigma      | `(n_components, )`  | Descending singular values.                                |
| sigma_plus | -                   | Marchenko-Pastur noise floor for heterogenous degree data. |
| n_signal   | -                   | Count of components above the noise floor.                 |
| params     | -                   | -                                                          |

Each embedding coordinate captures an orthogonal co-localisation pattern.

Consider two clusters A and B each composed of sub-clusters. The mean IDKFA embedding for each ground-truth subcluster is:

| Group | Axis 1 | Axis 2 | Axis 3 |
| ----- | ------ | ------ | ------ |
| A1    | -0.81  | +1.14  | +0.01  |
| A2    | -0.83  | -1.14  | -0.02  |
| B1    | +0.80  | -0.02  | +1.13  |
| B2    | +0.82  | +0.00  | -1.11  |

The first embedding axis separates the largest source of structure, A from B. The second axis separates the next strongest independent structure, A1 from A2, with all B samples having near-zero coordinates along this axis since they co-localise with each other and contribute no differential assignment signal that is orthogonal to the first axis. The third axis then separates B1 from B2 in the same way.

By looking at the graph of ranked singular values above the noise floor threshold its possible to find the structures present within the data that are actually supported by the data, rather than having to pre-specify/sweep a number of clusters or a resolution or whatever. Multi-scale structures manifest within this as a plateau (for the biggest scales of co-localisation), then a drop to a smaller plateau (for within larger structure co-localisation patterns), and so on.

---

## Installation

```bash
pip install git+https://github.com/cs17jjc/idkfa.git
```

```bash
uv add git+https://github.com/cs17jjc/idkfa.git
```

### Requirements

- Python >= 3.10
- numpy >= 1.24
- scipy >= 1.10
- faiss-cpu >= 1.7

---

## Reference To Previous Works

`idkfa.kernel` implements the aNNE isolation kernel of Qin et al. (2019), which proposed Voronoi diagrams as the partitioning mechanism for the isolation kernel originally introduced by Ting, Zhu & Zhou (KDD 2018). The compact integer assignment representation follows Ting, Wells & Washio (2021). Rather than collapsing assignments into a sample-to-sample similarity matrix, IDKFA passes them directly to SVD via randomised truncated SVD (Halko, Martinsson & Tropp, 2011). The Marchenko-Pastur noise floor for heterogeneous degree data is derived using the Silverstein-Choi (1995) fixed-point equations.

### References

- Qin, X., Ting, K.M., Zhu, Y., Lee, V.C.S. (2019). Nearest-neighbour-induced isolation similarity and its impact on density-based clustering. *Proceedings of the AAAI Conference on Artificial Intelligence*, 33(01), 4755–4762.
- Ting, K.M., Zhu, Y., Zhou, Z.-H. (2018). Isolation kernel and its effect on SVM. *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2329–2337.
- Ting, K.M., Wells, J.R., Washio, T. (2021). Isolation kernel: the X factor in efficient and effective large scale online kernel learning. *Data Mining and Knowledge Discovery*, 35(6), 2282–2312.
- Halko, N., Martinsson, P.G., Tropp, J.A. (2011). Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review*, 53(2), 217–288.
- Silverstein, J.W., Choi, S.I. (1995). Analysis of the limiting spectral distribution of large dimensional random matrices. *Journal of Multivariate Analysis*, 54(2), 295–309.
