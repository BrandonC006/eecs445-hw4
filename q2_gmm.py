"""
EECS 445 - Introduction to Machine Learning
Winter 2026 - HW4 - q2_gmm.py
The gmm function takes in as input a data matrix X and a number of gaussians in
the mixture model

The implementation assumes that the covariance matrix is shared and is a
spherical diagonal covariance matrix
"""

from scipy.stats import multivariate_normal
import numpy as np

import matplotlib.pyplot as plt


def calc_logpdf(x, mean, cov):
    """Return log probability density."""
    x = multivariate_normal.logpdf(x, mean=mean, cov=cov)
    return x


def gmm(trainX, num_K, num_iter=10, plot=False):
    """Fit a gaussian mixture model on trainX data with num_K clusters.

    trainX is a NxD matrix containing N datapoints, each with D features
    num_K is the number of clusters or mixture components
    num_iter is the maximum number of EM iterations run over the dataset

    Description of other variables:
        - mu, which is KxD, the coordinates of the means
        - p, which is Kx1 and represents the cluster proportions
        - z, which is NxK, has at each z(n,k) the probability that the nth
          data point belongs to cluster k, specifying the cluster associated
          with each data point
        - si2 is the estimated (shared) variance of the data
        - BIC is the Bayesian Information Criterion (smaller BIC is better)
    """
    N = trainX.shape[0]
    D = trainX.shape[1]

    if num_K >= N:
        print("You are trying too many clusters")
        raise ValueError
    if plot and D != 2:
        print("Can only visualize if D = 2")
        raise ValueError

    si2 = 5  # Initialization of variance
    p = np.ones((num_K, 1)) / num_K  # Uniformly initialize cluster proportions
    mu = np.random.randn(num_K, D)  # Random initialization of clusters
    z = np.zeros(
        [N, num_K]
    )  # Matrix containing cluster membership probability for each point

    if plot:
        plt.ion()
        fig = plt.figure()
    for i in range(0, num_iter):
        """Iterate through one loop of the EM algorithm."""
        if plot:
            plt.clf()
            xVals = trainX[:, 0]
            yVals = trainX[:, 1]
            x = np.linspace(np.min(xVals), np.max(xVals), 500)
            y = np.linspace(np.min(yVals), np.max(yVals), 500)
            X, Y = np.meshgrid(x, y)
            pos = np.array([X.flatten(), Y.flatten()]).T
            plt.scatter(xVals, yVals, color="black")
            pdfs = []
            for k in range(num_K):
                rv = multivariate_normal(mu[k], si2)
                pdfs.append(rv.pdf(pos).reshape(500, 500))
            pdfs = np.array(pdfs)
            plt.contourf(X, Y, np.max(pdfs, axis=0), alpha=0.8)
            plt.pause(0.01)

        """
        E-Step
        In the first step, we find the expected log-likelihood of the data
        which is equivalent to:
        Finding cluster assignments for each point probabilistically
        In this section, you will calculate the values of z(n,k) for all n and
        k according to current values of si2, p and mu
        """
        for i in range(N):
            scores = np.zeros(num_K)
            for k in range(num_K):
                density = gaussian(trainX[i], mu[k], si2)
                scores[k] = p[k, 0] * density
            z[i, :] = scores / scores.sum()
            
        """
        M-step
        Compute the GMM parameters from the expressions which you have in the spec
        """
        counts = z.sum(axis=0)
        p = (counts / N).reshape(num_K, 1)

        for k in range(num_K):
            weighted_sum = np.zeros(D)
            for i in range(N):
                weighted_sum += z[i, k] * trainX[i]
            mu[k] = weighted_sum / counts[k]

        weighted_sum2 = 0.0
        for k in range(num_K):
            for i in range(N):
                distance2 = np.sum((trainX[i] - mu[k]) ** 2)
                weighted_sum2 += z[i, k] * distance2
        si2 = (1 / (N * D)) * weighted_sum2

    if plot:
        plt.ioff()
        plt.savefig('visualize_clusters.png')

    loglikelihood = 0.0
    for i in range(N):
        point_density = 0.0
        for k in range(num_K):
            point_density += p[k, 0] * gaussian(trainX[i], mu[k], si2)
        loglikelihood += np.log(point_density)
            
    m = num_K * D + (num_K - 1) + 1
    BIC = m * np.log(N) - 2 * loglikelihood

    return mu, p, z, si2, float(BIC)

def gaussian(xi, mu, si2):
    D = xi.shape[0]
    return (1.0 / np.sqrt((2.0 * np.pi * si2) ** D)) * np.exp(-np.sum((xi - mu) ** 2) / (2 * si2))
