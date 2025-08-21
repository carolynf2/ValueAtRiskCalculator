import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from typing import List, Union, Optional
import warnings

class VaRCalculator:
    """
    Value at Risk (VaR) Calculator implementing multiple methodologies:
    - Historical Simulation
    - Parametric (Normal Distribution)
    - Monte Carlo Simulation
    """
    
    def __init__(self, returns: Union[List, np.ndarray, pd.Series]):
        """
        Initialize VaR calculator with return data
        
        Args:
            returns: Historical returns data (daily, weekly, etc.)
        """
        if isinstance(returns, pd.Series):
            self.returns = returns.values
        else:
            self.returns = np.array(returns)
        
        if len(self.returns) < 30:
            warnings.warn("Less than 30 observations may lead to unreliable VaR estimates")
    
    def historical_var(self, confidence_level: float = 0.95, 
                      time_horizon: int = 1) -> float:
        """
        Calculate VaR using Historical Simulation method
        
        Args:
            confidence_level: Confidence level (e.g., 0.95 for 95%)
            time_horizon: Time horizon in periods (default: 1 day)
            
        Returns:
            VaR value (positive number represents loss)
        """
        if time_horizon > 1:
            scaled_returns = self.returns * np.sqrt(time_horizon)
        else:
            scaled_returns = self.returns
        
        percentile = (1 - confidence_level) * 100
        var_value = -np.percentile(scaled_returns, percentile)
        
        return var_value
    
    def parametric_var(self, confidence_level: float = 0.95, 
                      time_horizon: int = 1) -> float:
        """
        Calculate VaR using Parametric method (assumes normal distribution)
        
        Args:
            confidence_level: Confidence level (e.g., 0.95 for 95%)
            time_horizon: Time horizon in periods (default: 1 day)
            
        Returns:
            VaR value (positive number represents loss)
        """
        mean_return = np.mean(self.returns)
        std_return = np.std(self.returns, ddof=1)
        
        if time_horizon > 1:
            mean_return = mean_return * time_horizon
            std_return = std_return * np.sqrt(time_horizon)
        
        z_score = stats.norm.ppf(1 - confidence_level)
        var_value = -(mean_return + z_score * std_return)
        
        return var_value
    
    def monte_carlo_var(self, confidence_level: float = 0.95, 
                       time_horizon: int = 1, 
                       simulations: int = 10000) -> float:
        """
        Calculate VaR using Monte Carlo simulation
        
        Args:
            confidence_level: Confidence level (e.g., 0.95 for 95%)
            time_horizon: Time horizon in periods (default: 1 day)
            simulations: Number of Monte Carlo simulations
            
        Returns:
            VaR value (positive number represents loss)
        """
        mean_return = np.mean(self.returns)
        std_return = np.std(self.returns, ddof=1)
        
        np.random.seed(42)  # For reproducibility
        
        if time_horizon > 1:
            simulated_returns = np.random.normal(
                mean_return * time_horizon,
                std_return * np.sqrt(time_horizon),
                simulations
            )
        else:
            simulated_returns = np.random.normal(
                mean_return,
                std_return,
                simulations
            )
        
        percentile = (1 - confidence_level) * 100
        var_value = -np.percentile(simulated_returns, percentile)
        
        return var_value
    
    def expected_shortfall(self, confidence_level: float = 0.95, 
                          method: str = 'historical') -> float:
        """
        Calculate Expected Shortfall (Conditional VaR)
        
        Args:
            confidence_level: Confidence level (e.g., 0.95 for 95%)
            method: Method to use ('historical', 'parametric', 'monte_carlo')
            
        Returns:
            Expected Shortfall value
        """
        if method == 'historical':
            percentile = (1 - confidence_level) * 100
            threshold = np.percentile(self.returns, percentile)
            tail_losses = self.returns[self.returns <= threshold]
            return -np.mean(tail_losses)
        
        elif method == 'parametric':
            mean_return = np.mean(self.returns)
            std_return = np.std(self.returns, ddof=1)
            z_score = stats.norm.ppf(1 - confidence_level)
            
            # Expected shortfall for normal distribution
            es_value = -(mean_return - std_return * stats.norm.pdf(z_score) / (1 - confidence_level))
            return es_value
        
        else:
            raise ValueError("Method must be 'historical' or 'parametric'")
    
    def portfolio_var(self, weights: List[float], 
                     covariance_matrix: np.ndarray,
                     confidence_level: float = 0.95) -> float:
        """
        Calculate portfolio VaR given weights and covariance matrix
        
        Args:
            weights: Portfolio weights
            covariance_matrix: Covariance matrix of returns
            confidence_level: Confidence level
            
        Returns:
            Portfolio VaR value
        """
        weights = np.array(weights)
        portfolio_variance = np.dot(weights.T, np.dot(covariance_matrix, weights))
        portfolio_std = np.sqrt(portfolio_variance)
        
        z_score = stats.norm.ppf(1 - confidence_level)
        portfolio_var = -z_score * portfolio_std
        
        return portfolio_var
    
    def backtest_var(self, var_estimates: List[float], 
                    actual_returns: List[float],
                    confidence_level: float = 0.95) -> dict:
        """
        Backtest VaR estimates using actual returns
        
        Args:
            var_estimates: List of VaR estimates
            actual_returns: List of actual returns
            confidence_level: Confidence level used for VaR
            
        Returns:
            Dictionary with backtest results
        """
        var_estimates = np.array(var_estimates)
        actual_returns = np.array(actual_returns)
        
        # Convert VaR to losses (negative returns)
        violations = actual_returns < -var_estimates
        violation_rate = np.mean(violations)
        expected_rate = 1 - confidence_level
        
        # Kupiec Test
        n_observations = len(violations)
        n_violations = np.sum(violations)
        
        if n_violations == 0:
            kupiec_stat = 0
        else:
            lr_ratio = (violation_rate / expected_rate) ** n_violations * \
                      ((1 - violation_rate) / (1 - expected_rate)) ** (n_observations - n_violations)
            kupiec_stat = -2 * np.log(lr_ratio)
        
        # Critical value for 95% confidence (chi-square with 1 df)
        critical_value = 3.841
        kupiec_reject = kupiec_stat > critical_value
        
        return {
            'violation_rate': violation_rate,
            'expected_rate': expected_rate,
            'number_of_violations': n_violations,
            'total_observations': n_observations,
            'kupiec_statistic': kupiec_stat,
            'kupiec_reject_h0': kupiec_reject,
            'violations': violations
        }
    
    def plot_var_comparison(self, confidence_levels: List[float] = [0.90, 0.95, 0.99]):
        """
        Plot comparison of VaR methods across different confidence levels
        """
        methods = ['Historical', 'Parametric', 'Monte Carlo']
        var_results = {method: [] for method in methods}
        
        for conf_level in confidence_levels:
            var_results['Historical'].append(self.historical_var(conf_level))
            var_results['Parametric'].append(self.parametric_var(conf_level))
            var_results['Monte Carlo'].append(self.monte_carlo_var(conf_level))
        
        plt.figure(figsize=(10, 6))
        x = np.arange(len(confidence_levels))
        width = 0.25
        
        for i, method in enumerate(methods):
            plt.bar(x + i * width, var_results[method], width, label=method)
        
        plt.xlabel('Confidence Level')
        plt.ylabel('VaR Value')
        plt.title('VaR Comparison Across Methods and Confidence Levels')
        plt.xticks(x + width, [f'{cl:.0%}' for cl in confidence_levels])
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def get_summary_statistics(self) -> dict:
        """
        Get summary statistics of the returns data
        """
        return {
            'count': len(self.returns),
            'mean': np.mean(self.returns),
            'std': np.std(self.returns, ddof=1),
            'min': np.min(self.returns),
            'max': np.max(self.returns),
            'skewness': stats.skew(self.returns),
            'kurtosis': stats.kurtosis(self.returns),
            'jarque_bera_stat': stats.jarque_bera(self.returns)[0],
            'jarque_bera_pvalue': stats.jarque_bera(self.returns)[1]
        }


def example_usage():
    """
    Example usage of the VaR Calculator
    """
    # Generate sample return data (normally distributed)
    np.random.seed(42)
    sample_returns = np.random.normal(0.001, 0.02, 252)  # Daily returns for 1 year
    
    # Initialize VaR calculator
    var_calc = VaRCalculator(sample_returns)
    
    print("=== VaR Calculator Example ===\n")
    
    # Calculate VaR using different methods
    confidence_level = 0.95
    
    hist_var = var_calc.historical_var(confidence_level)
    param_var = var_calc.parametric_var(confidence_level)
    mc_var = var_calc.monte_carlo_var(confidence_level)
    
    print(f"95% VaR Estimates:")
    print(f"Historical Simulation: {hist_var:.4f} ({hist_var*100:.2f}%)")
    print(f"Parametric (Normal):   {param_var:.4f} ({param_var*100:.2f}%)")
    print(f"Monte Carlo:           {mc_var:.4f} ({mc_var*100:.2f}%)")
    
    # Calculate Expected Shortfall
    es_hist = var_calc.expected_shortfall(confidence_level, 'historical')
    es_param = var_calc.expected_shortfall(confidence_level, 'parametric')
    
    print(f"\n95% Expected Shortfall:")
    print(f"Historical: {es_hist:.4f} ({es_hist*100:.2f}%)")
    print(f"Parametric: {es_param:.4f} ({es_param*100:.2f}%)")
    
    # Portfolio VaR example
    weights = [0.6, 0.4]  # Two-asset portfolio
    cov_matrix = np.array([[0.0004, 0.0002], [0.0002, 0.0009]])
    portfolio_var = var_calc.portfolio_var(weights, cov_matrix, confidence_level)
    
    print(f"\nPortfolio VaR (95%): {portfolio_var:.4f} ({portfolio_var*100:.2f}%)")
    
    # Summary statistics
    stats_summary = var_calc.get_summary_statistics()
    print(f"\n=== Return Statistics ===")
    print(f"Mean: {stats_summary['mean']:.6f}")
    print(f"Std Dev: {stats_summary['std']:.6f}")
    print(f"Skewness: {stats_summary['skewness']:.4f}")
    print(f"Kurtosis: {stats_summary['kurtosis']:.4f}")
    print(f"Jarque-Bera p-value: {stats_summary['jarque_bera_pvalue']:.4f}")


if __name__ == "__main__":
    example_usage()