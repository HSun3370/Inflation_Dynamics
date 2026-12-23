```{raw:typst}
#set page(margin: auto)
```

# OLS Results (Quarterly)

Estimation results of the seven mean models on the quarterly effective sample (1969Q2--2026Q3, 230 observations) with HAC(12) standard errors in parentheses below each estimate. (The log-likelihood is computed under the Gaussian assumption.) ARX(1,1) has the lowest AIC and BIC.

**Zero**:

$$
\hat{\pi}_{t+1} = 0
$$

No conditional mean and no estimated coefficients. Residuals $u_{t+1} = \pi_{t+1}$.

- Log-likelihood: **-384.114**
- AIC: **770.228**, BIC: **773.667**
- Residual skewness: **0.407**, excess kurtosis: **4.206**

**SPF forecast**:

$$
\hat{\pi}_{t+1} = SPF_t
$$

No estimated coefficients. Residuals $u_{t+1} = \pi_{t+1} - SPF_t$.

- Log-likelihood: **-232.436**
- AIC: **466.871**, BIC: **470.309**
- Residual skewness: **-0.693**, excess kurtosis: **7.702**

**ARX(1,0)**:

$$
\begin{array}{rl}
\hat{\pi}_{t+1} = & \begin{array}{cc}
0.4010 & +\,0.5894\,\pi_t \\
(0.087) & (0.121)
\end{array}
\end{array}
$$

- Log-likelihood: **-235.369**
- AIC: **474.739**, BIC: **481.615**
- Residual skewness: **-0.732**, excess kurtosis: **6.997**

**ARX(1,1)**:

$$
\begin{array}{rl}
\hat{\pi}_{t+1} = & \begin{array}{ccc}
0.0798 & +\,0.2862\,\pi_t & +\,0.7529\,SPF_t \\
(0.085) & (0.107) & (0.163)
\end{array}
\end{array}
$$

- Log-likelihood: **-216.769**
- AIC: **439.538**, BIC: **449.852**
- Residual skewness: **-1.034**, excess kurtosis: **8.486**

**ARX(2,0)**:

$$
\begin{array}{rl}
\hat{\pi}_{t+1} = & \begin{array}{ccc}
0.2859 & +\,0.4211\,\pi_t & +\,0.2849\,\pi_{t-1} \\
(0.085) & (0.079) & (0.087)
\end{array}
\end{array}
$$

- Log-likelihood: **-225.631**
- AIC: **457.262**, BIC: **467.576**
- Residual skewness: **-1.252**, excess kurtosis: **10.192**

**ARX(2,1)**:

$$
\begin{array}{rl}
\hat{\pi}_{t+1} = & \begin{array}{cccc}
0.0873 & +\,0.2751\,\pi_t & +\,0.0872\,\pi_{t-1} & +\,0.6526\,SPF_t \\
(0.084) & (0.094) & (0.124) & (0.244)
\end{array}
\end{array}
$$

- Log-likelihood: **-216.097**
- AIC: **440.193**, BIC: **453.946**
- Residual skewness: **-1.189**, excess kurtosis: **9.393**

**ARX(2,2)**:

$$
\begin{array}{rl}
\hat{\pi}_{t+1} = & \begin{array}{ccccc}
0.0847 & +\,0.2804\,\pi_t & +\,0.0923\,\pi_{t-1} & +\,0.5150\,SPF_t & +\,0.1283\,SPF_{t-1} \\
(0.085) & (0.099) & (0.123) & (0.397) & (0.271)
\end{array}
\end{array}
$$

- Log-likelihood: **-216.036**
- AIC: **442.072**, BIC: **459.262**
- Residual skewness: **-1.201**, excess kurtosis: **9.434**
