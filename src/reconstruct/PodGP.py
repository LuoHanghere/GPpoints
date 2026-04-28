import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import gpytorch

class POD_GP:

    
    def __init__(self, n_modes=5):
        self.n_modes = n_modes  # Number of POD modes to keep
        self.mean_field = None  # Mean temperature field
        self.modes = None      # POD modes
        self.gp_model = None   # GP model for coefficient prediction
        self.likelihood = None # GP likelihood
        self.eigenvalues = None
        
    def pod_decomposition(self, data):
     
        self.mean_field = np.mean(data, axis=0)
        
        fluctuations = data - self.mean_field
        
        R = np.dot(fluctuations, fluctuations.T) / len(data)
        
        eigenvalues, eigenvectors = np.linalg.eigh(R)
        
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        self.eigenvalues = eigenvalues 
        #选择模态数计算
        #total_energy = np.sum(eigenvalues)
        #cum_energy = np.cumsum(eigenvalues) / total_energy
        #print(cum_energy)
    
        self.modes = np.dot(fluctuations.T, eigenvectors) / np.sqrt(eigenvalues * len(data))
        self.modes = self.modes[:, :self.n_modes]  # Keep only n_modes
 
        coefficients = np.dot(fluctuations, self.modes)
        
        return eigenvalues, coefficients

    def plot_pod_energy(self, save_path=None):
        """
        绘制POD模态累积能量贡献图
        参数:
            save_path: 图片保存路径
        """
        if self.eigenvalues is None:
            raise ValueError("执行POD分解")
        
        total_energy = np.sum(self.eigenvalues)
        energy_ratio = self.eigenvalues / total_energy
        cumulative_energy = np.cumsum(energy_ratio) * 100
    
        # 创建图形
        plt.figure(figsize=(8, 6))
    
        # 绘制累积能量曲线(红色实线带圆圈标记)
        plt.plot(range(len(cumulative_energy)), cumulative_energy, 
                 'r-o', markersize=5, linewidth=2,
                 markerfacecolor='white', markeredgewidth=1.5)
    
        # 设置坐标轴范围
        plt.xlim(0, 100)
        plt.ylim(98.90, 100.25)
    
        # 设置刻度(精确匹配图中刻度)
        plt.xticks([0, 5, 10, 15, 20, 25, 30,40,50,60,70,80,90,100])
        y_min = 98.90
        y_max = 100.25
        num_ticks = 50

        y_ticks = np.linspace(y_min, y_max, num_ticks)

        plt.yticks(y_ticks)
    
        # 添加标签和标题
        plt.xlabel('Number of POD Modes (M)', fontsize=12)
        plt.ylabel('Cumulative Energy Contribution (%)', fontsize=12)
        plt.title('Cumulative Energy Contribution of Modes', fontsize=14)
        
        # 添加网格和图例
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(loc='lower right', fontsize=10)
    
        # 调整布局并保存
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def train_gp(self, X_train, y_train, epochs=2000, lr=0.1, verbose_every=100):
    
        train_x = torch.tensor(X_train, dtype=torch.float32)
        train_y = torch.tensor(y_train, dtype=torch.float32)
        

        class MultitaskGPModel(gpytorch.models.ExactGP):
            def __init__(self, train_x, train_y, likelihood, n_tasks, n_latents):
                super().__init__(train_x, train_y, likelihood)
                self.mean_module = gpytorch.means.MultitaskMean(
                    gpytorch.means.ConstantMean(), 
                    num_tasks=n_tasks
                )
                self.covar_module = gpytorch.kernels.MultitaskKernel(
                    gpytorch.kernels.RBFKernel(), 
                    num_tasks=n_tasks, 
                    rank=n_latents
                )
            
            def forward(self, x):
                mean_x = self.mean_module(x)
                covar_x = self.covar_module(x)
                return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)
   
        self.likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
            num_tasks=self.n_modes
        )
        self.gp_model = MultitaskGPModel(
            train_x, train_y, 
            self.likelihood,
            n_tasks=self.n_modes,
            n_latents=min(self.n_modes, 5)  
        )
        
        # Train the model
        self.gp_model.train()
        self.likelihood.train()
        
        optimizer = torch.optim.Adam(self.gp_model.parameters(), lr=lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.gp_model)
        
        print("Training Gaussian Process...")
        for epoch in range(epochs):
            optimizer.zero_grad()
            output = self.gp_model(train_x)
            loss = -mll(output, train_y)
            loss.backward()
            optimizer.step()
            if verbose_every and (epoch % verbose_every == 0):
                print(f'Epoch {epoch + 1} - Loss: {loss.item()}')
    
    def predict_coefficients(self, boundary_conditions):
      
        test_x = torch.tensor(boundary_conditions, dtype=torch.float32)
    
        self.gp_model.eval()
        self.likelihood.eval()
        
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            preds = self.gp_model(test_x)
            means = preds.mean.numpy()
            variances = preds.covariance_matrix.numpy()
        
        return means, variances
    
    def reconstruct_field(self, coefficients):
   
        return self.mean_field + np.dot(coefficients, self.modes.T)

    def reconstruct_field_cov(self, pod_cov):
     
        temp=np.dot(self.modes,pod_cov)
        return np.dot(temp,self.modes.T) 


def read_excel_data(bc_file, temp_file):
 
    bc_df = pd.read_excel(bc_file, header=None)
    boundary_conditions = bc_df.values
    
    temp_df = pd.read_excel(temp_file, header=None)
    temperature_fields = temp_df.values.T
    print(f"边界条件文件形状: {bc_df.shape}")
    print(f"温度场文件形状: {temp_df.shape}")
    print(f"边界条件数组形状: {boundary_conditions.shape}")
    print(f"温度场数组形状: {temperature_fields.shape}")
    
    assert len(boundary_conditions) == len(temperature_fields), \
        "Number of boundary condition sets and temperature fields must match"
    
    return boundary_conditions, temperature_fields

def main():
    bc_file = r'E:\CXY\PodGp\boundary\TwoHoleBoundaryMassRateSet.xlsx'
    temp_file = r'E:\CXY\PodGp\DataSet\TempMassInlet.xlsx'
    
 
    boundary_conditions, temperature_fields = read_excel_data(bc_file, temp_file)
    print(f"Loaded {len(boundary_conditions)} samples")
 
    pod_gp = POD_GP(n_modes=5)
    eigenvalues, coefficients = pod_gp.pod_decomposition(temperature_fields)
   
    print("\nPOD Results:")
    print("Eigenvalues (energy content):", eigenvalues[:10])
    print("Coefficients matrix shape:", coefficients.shape)
    
    pod_gp.train_gp(boundary_conditions, coefficients)
    
    test_bc = np.array([[0.03136,0.0002863,0.0002863,317,297,297]])  # Example boundary conditions
    pred_coeff, pred_var = pod_gp.predict_coefficients(test_bc)
    
    print("\nPredicted Coefficients:")
    print(pred_coeff)
    
    reconstructed_fields = pod_gp.reconstruct_field(pred_coeff)
    reconstructed_fields_cov = pod_gp.reconstruct_field_cov(pred_var)

    save_path = r'E:\CXY\PodGp\Predict\bc-0.3-317-297'
    pod_gp.plot_pod_energy(f'{save_path}/pod_energy_plot.png')
    pd.DataFrame(pred_coeff).to_excel(f'{save_path}/predicted_coefficients.xlsx', index=False, header=False)
    pd.DataFrame(pred_var).to_excel(f'{save_path}/predicted_POD_var.xlsx', index=False, header=False)
    pd.DataFrame(reconstructed_fields).to_csv(f'{save_path}/reconstructed_fields.csv', index=False, header=False)
    pd.DataFrame(reconstructed_fields_cov).to_csv(f'{save_path}/reconstructed_fields_cov.csv', index=False, header=False)

if __name__ == "__main__":
    main()
