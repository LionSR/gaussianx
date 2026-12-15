import jax
import jax.numpy as jnp
from flax import linen as nn


class Gaussian(nn.Module):
    """
    A Gaussian distribution model implemented as a Flax module.

    The probability density function for the multivariate normal distribution is:

    .. math:: f_{\mathbf{X}}(x_{1},\ldots,x_{k}) = \frac{\exp\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^{\mathrm{T}}\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)}{\sqrt{(2\pi)^{k}|\boldsymbol{\Sigma}|}}

    where :math:`\mu` is the mean vector and :math:`\Sigma` is the covariance matrix.

    Args:
        input_dim (int): The dimension of the input space.
        diag (bool, optional): Whether to use a diagonal covariance matrix. Defaults to True.
    """

    input_dim: int
    diag: bool = True

    def setup(self):
        """
        Setup the parameters of the Gaussian model.
        """
        self.mean = self.param("mean", nn.initializers.zeros, (self.input_dim,))

        if self.diag:
            self.scale_diag = self.param("scale_diag", nn.initializers.ones, (self.input_dim,))
        else:
            self.cov = self.param("cov", nn.initializers.normal(stddev=0.01), (self.input_dim, self.input_dim))

    def __call__(self, x):
        """
        Compute the log-probability of the input samples.

        Args:
            x (jax.numpy.ndarray): The input samples.

        Returns:
            jax.numpy.ndarray: The log-probabilities of the input samples.
        """
        if self.diag:
            log_prob = jax.scipy.stats.multivariate_normal.logpdf(x, mean=self.mean, cov=jnp.diag(self.scale_diag))
        else:
            log_prob = jax.scipy.stats.multivariate_normal.logpdf(x, mean=self.mean, cov=self.cov + jnp.eye(self.input_dim))

        return 0.5 * log_prob
