"""Validate mixture moments by exact Gaussian quadrature and limiting cases."""
import unittest
import numpy as np
from numpy.polynomial.hermite import hermgauss
from regime_moments import (gaussian_mixture_moments, average_predictive_moments,
                            jump_decomposition, predictive_moment_path)


def quadrature(weights,means,variances):
    nodes,node_weights=hermgauss(5)
    points=np.asarray(means)[...,None]+np.sqrt(2*np.asarray(variances))[...,None]*nodes
    probabilities=np.asarray(weights)[...,None]*node_weights/np.sqrt(np.pi)
    mu=np.sum(points*probabilities)
    centered=points-mu
    v=np.sum(probabilities*centered**2)
    return np.array([mu,v,np.sum(probabilities*centered**3)/v**1.5,
                     np.sum(probabilities*centered**4)/v**2])


class MomentTests(unittest.TestCase):
    def test_normal_and_shared_mean_limits(self):
        normal=gaussian_mixture_moments([[1]],[[2]],[[.4]]).iloc[0]
        np.testing.assert_allclose(normal[['mean','variance','skewness','kurtosis']],[2,.4,0,3])
        mixed=gaussian_mixture_moments([[.7,.3]],[[2,2]],[[.1,.8]]).iloc[0]
        self.assertEqual(mixed.skewness,0)
        self.assertGreater(mixed['kurtosis'],3)
        shifted=gaussian_mixture_moments([[.7,.3]],[[1000002,1000002]],[[.1,.8]]).iloc[0]
        np.testing.assert_allclose(shifted[['variance','skewness','kurtosis']],mixed[['variance','skewness','kurtosis']])

    def test_conditional_and_averaged_moments_match_gaussian_quadrature(self):
        weights=np.array([[.8,.2],[.35,.65],[.5,.5]])
        means=np.array([[.1,1.2],[-.3,1.1],[1.4,2.1]])
        variances=np.array([[.1,.7],[.1,.7],[.1,.7]])
        path=gaussian_mixture_moments(weights,means,variances)
        keys=['mean','variance','skewness','kurtosis']
        for t in range(3):
            np.testing.assert_allclose(path.loc[t,keys],quadrature(weights[t],means[t],variances[t]),atol=1e-13)
        for centered in [False,True]:
            target_means=means-path['mean'].to_numpy()[:,None] if centered else means
            exact=quadrature(weights/3,target_means,variances)
            actual=average_predictive_moments(path,centered=centered)
            np.testing.assert_allclose([actual[k] for k in keys],exact,atol=1e-13)
        self.assertNotAlmostEqual(path['kurtosis'].mean(),average_predictive_moments(path)['kurtosis'])

    def test_jump_term_matches_two_regime_formulas_given_current_regime(self):
        """Omega_{i,t} = sum_j p_ij sigma(j)^2 + p_i0 p_i1 [mu_{t+1}(0)-mu_{t+1}(1)]^2 for K=2."""
        import estimate_regime_switching_models as rs
        from test_estimation_methodology import synthetic_data
        arx11 = next(m for m in rs.mean_processes() if m.name == 'ARX(1,1)')
        model, _, _ = rs.build_model(synthetic_data(40), rs.ModelSpec(arx11, 'Normal', rs.SwitchingSpec(2, True, False)))
        params = model.start_params.copy()
        p = np.array([[.9, .1], [.3, .7]])  # rows S_t, columns S_{t+1}
        params[model.parameters['regime_transition']] = p.T[:-1].ravel()
        for i, (alpha, rho) in enumerate([(.1, .6), (.5, -.2)]):
            params[model.parameters[i, 'exog']] = [alpha, rho, .4]
        params[model.parameters['variance']] = [.05, .6]
        result = model.smooth(params, cov_type='none')
        path, innovation = jump_decomposition(result)
        x = model.exog
        mu = np.column_stack([x @ params[model.parameters[i, 'exog']] for i in range(2)])
        gap2 = (mu[:, 0]-mu[:, 1])**2
        sigma2 = np.array([.05, .6])
        np.testing.assert_allclose(innovation, p @ sigma2, atol=1e-14)
        for i in range(2):
            np.testing.assert_allclose(path[f'e_{i}'], mu @ p[i], atol=1e-12)
            np.testing.assert_allclose(path[f'omega_{i}'], p[i] @ sigma2 + p[i, 0]*p[i, 1]*gap2, atol=1e-12)
        ex_ante = np.asarray(result.predicted_marginal_probabilities)
        np.testing.assert_allclose(path.jump_term, ex_ante[:, 0]*ex_ante[:, 1]*gap2, atol=1e-12)
        moments = predictive_moment_path(result)
        np.testing.assert_allclose(path.variance, moments.variance, atol=1e-12)


if __name__=='__main__':
    unittest.main()
