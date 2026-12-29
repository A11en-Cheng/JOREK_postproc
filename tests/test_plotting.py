"""
测试绘图/可视化模块
"""

import pytest
import numpy as np
import matplotlib.pyplot as plt
from unittest.mock import patch, MagicMock
from jorek_postproc.plotting import plot_surface_3d, plot_scatter_3d, plot_heat_flux_analysis
from jorek_postproc.data_models import PlottingConfig, BoundaryQuantitiesData


class TestPlottingModule:
    """测试绘图模块"""
    
    @pytest.fixture(autouse=True)
    def cleanup(self):
        """在每个测试后清理图表"""
        yield
        plt.close('all')
    
    @patch('jorek_postproc.plotting.plt.show')
    def test_plot_surface_3d_basic(self, mock_show, sample_grid_data, plotting_config):
        """测试基本3D曲面绘图"""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        
        # plot_surface_3d currently returns None and closes fig
        with patch.object(ax, 'plot_surface') as mock_plot:
             plot_surface_3d(sample_grid_data, fig, ax, plotting_config)
             assert mock_plot.called
             
        # Verify show called since save_path is None
        assert mock_show.called
    
    @patch('jorek_postproc.plotting.plt.show')
    def test_plot_scatter_3d_basic(self, mock_show, sample_1d_data, plotting_config):
        """测试基本3D散点绘图"""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        
        with patch.object(ax, 'scatter') as mock_scatter:
            plot_scatter_3d(sample_1d_data, fig, ax, plotting_config)
            assert mock_scatter.called
        
        assert mock_show.called

    @patch('jorek_postproc.plotting.plt.show')
    def test_plot_heat_flux_analysis_2d(self, mock_show, sample_grid_data, plotting_config):
        """测试2D热流分析图"""
        try:
            plot_heat_flux_analysis(sample_grid_data, plotting_config)
        except Exception as e:
            pytest.fail(f"plot_heat_flux_analysis failed: {e}")
            
        # It calls show() if no save_path
        assert mock_show.called

    def test_plot_heat_flux_analysis_arc_length_without_theta(self, tmp_path):
        """弧长模式下 theta 为 None 也能正常绘制 2D 展开图"""
        n_phi, n_theta = 4, 8
        phi_1d = np.linspace(-np.pi, np.pi, n_phi, endpoint=False)
        theta_1d = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        PHI, THETA = np.meshgrid(phi_1d, theta_1d, indexing="ij")
        R = 1.0 + 0.3 * np.cos(THETA)
        Z = 0.3 * np.sin(THETA)
        values = np.random.rand(n_phi, n_theta) * 1e6
        arc_length = np.tile(np.linspace(0.0, 1.0, n_theta), (n_phi, 1))
        data = BoundaryQuantitiesData(
            R=R,
            Z=Z,
            phi=PHI,
            data=values,
            data_name="test_data",
            grid_shape=(n_phi, n_theta),
            theta=None,
            arc_length=arc_length,
        )
        save_path = tmp_path / "arc_only.png"
        config = PlottingConfig(use_arc_length=True, find_max=True, dpi=50)
        plot_heat_flux_analysis(data, config, save_path=str(save_path))
        assert save_path.is_file()

    def test_plot_heat_flux_analysis_without_theta_or_arc_returns(self, tmp_path):
        """既没有 theta 也没有 arc_length 时安全返回"""
        n_phi, n_theta = 4, 8
        phi_1d = np.linspace(-np.pi, np.pi, n_phi, endpoint=False)
        theta_1d = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        PHI, THETA = np.meshgrid(phi_1d, theta_1d, indexing="ij")
        R = 1.0 + 0.3 * np.cos(THETA)
        Z = 0.3 * np.sin(THETA)
        values = np.random.rand(n_phi, n_theta) * 1e6
        data = BoundaryQuantitiesData(
            R=R,
            Z=Z,
            phi=PHI,
            data=values,
            data_name="test_data",
            grid_shape=(n_phi, n_theta),
            theta=None,
            arc_length=None,
        )
        save_path = tmp_path / "no_axis.png"
        config = PlottingConfig(use_arc_length=True, dpi=50)
        plot_heat_flux_analysis(data, config, save_path=str(save_path))
        assert not save_path.exists()

    @patch('jorek_postproc.plotting.plt.show')
    def test_plot_surface_with_max_point(self, mock_show, sample_grid_data):
        """测试带有最大值标记的曲面绘图"""
        config = PlottingConfig(find_max=True)
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        
        with patch.object(ax, 'plot_surface') as mock_plot:
            with patch('jorek_postproc.plotting.plot_max_point') as mock_max_point:
                plot_surface_3d(sample_grid_data, fig, ax, config)
                
                assert mock_plot.called
                assert mock_max_point.called

 
class TestPlottingEdgeCases:
    """测试边界情况"""
    
    @patch('jorek_postproc.plotting.plt.show')
    def test_plot_single_point(self, mock_show):
        """测试单点数据绘图"""
        data = BoundaryQuantitiesData(
            R=np.array([5.0]),
            Z=np.array([0.0]),
            phi=np.array([0.0]),
            data=np.array([1e6]),
            data_name='single'
        )
        
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        plot_scatter_3d(data, fig, ax)

    @patch('jorek_postproc.plotting.plt.show')
    def test_plot_with_nan_values(self, mock_show):
        """测试包含NaN值的绘图"""
        # Should not crash
        data = BoundaryQuantitiesData(
            R=np.array([5.0, 6.0, 7.0]),
            Z=np.array([0.0, 0.0, 0.0]),
            phi=np.array([0.0, 0.0, 0.0]),
            data=np.array([1e6, np.nan, 1e6]),
            data_name='with_nan'
        )
        
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        plot_scatter_3d(data, fig, ax)

