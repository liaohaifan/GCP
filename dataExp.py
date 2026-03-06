import torch
import numpy as np
from numpy import genfromtxt
from torch.utils.data import TensorDataset, DataLoader

from SolMIDA_config import DEFAULT_DTYPE

NP_DTYPE = np.dtype(DEFAULT_DTYPE)
TORCH_DTYPE = {
    np.dtype(np.float64): torch.float64,
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float16): torch.float16,
}.get(NP_DTYPE, torch.float32)


class ExpData(torch.nn.Module):
    def __init__(self, rate, seed, root_path, isLUT=3, num=None, fluid=None, device='cpu'):
        super(ExpData, self).__init__()
        # Dimension sorted by L[m], M[kg], T[s], I[A], Theta[K], N[mol], J[cd]
        self.device = device
        self.root_path = root_path + '/CHFBench/csv/'

        self.x_data, self.y_data, self.D, self.D_out, self.data_origin, self.fluid_names \
                = self.load_chf_fluid_name(isLUT=isLUT, name=fluid, num=num)

        self.x_Barnett, _, _, _ = self.load_chf_18prop(num=num)

        (self.x_train, self.y_train, self.x_val, self.y_val,
         self.train_dl, self.vali_dl) = self.get_TraValbyRate(rate=rate, seed=seed)

    def _load_csv(self, csv_path, start=2, end=None):
        data = genfromtxt(csv_path, dtype=NP_DTYPE, delimiter=',', skip_header=2)
        if end is not None:
            return data[:, start:end]
        else:
            return data[:, start:]

    def _load_csv_num(self, csv_path, num=None, start=2, end=None):
        data = np.genfromtxt(csv_path, dtype=NP_DTYPE, delimiter=',', skip_header=2)
        if num is not None:
            a, b = num
            mask = (data[:, 0] == a) & (data[:, 1] == b)
            data = data[mask]
        if end is not None:
            return data[:, start:end]
        else:
            return data[:, start:]

    def _load_csv_dim(self):
        name = 'csv_test_250207.csv'
        data = np.genfromtxt(self.root_path + name, dtype=NP_DTYPE, delimiter=',', skip_header=1)
        return data

    def load_chf(self, isLUT=3, num=None):
        name1 = 'table-2006-250313-16prop-csv.csv'
        name2 = 'YK-250806-16prop-csv.csv'

        data1 = self._load_csv(self.root_path + name1)
        data2 = self._load_csv_num(self.root_path + name2, num=num)
        print(len(data1), len(data2))
        if isLUT == 3:
            data_combined = np.vstack((data2, data1))  # Horizontally stack the two datasets
        elif isLUT == 2:
            data_combined = data2
        else:
            data_combined = data1

        data_x = data_combined[:, :-3]  # All columns except the last one for features
        data_y = data_combined[:, [-1]]  # The last column for labels

        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg, 11kf, 12kg, 13eta, 14G, 15g], 16Bo*
        D = np.array([[+1, +1, -3, -3, -3, -1, -1, +2, +2, +2, +2, +1, +1, +0, -2, +1],  # L (m)
                      [+0, +0, +1, +1, +1, +1, +1, +0, +0, +0, +0, +1, +1, +1, +1, +0],  # M (kg)
                      [+0, +0, +0, +0, +0, -1, -1, -2, -2, -2, -2, -3, -3, -2, -1, -2],  # T (s)
                      [+0, +0, +0, +0, +0, +0, +0, +0, +0, -1, -1, -1, -1, +0, +0, +0],  # Theta (K)
                      [+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5]])  # Num (-)
        D = D[[0, 1, 2, 3], :]
        D_out = np.array([[0.],
                          [0.],
                          [0.],
                          [0.]])
        return data_x, data_y, D, D_out

    def load_chf_origin(self, isLUT=3, num=None):
        name1 = 'table-2006-250313-origin-noname.csv'
        name2 = 'YK-250806-origin.csv'

        # 0d, 1Lh, 2xin, 3P/Pc, 4P, 5G, 6qw, 7Bo
        data1 = self._load_csv(self.root_path + name1, start=5, end=13)
        data2 = self._load_csv_num(self.root_path + name2, num=num, start=5, end=13)
        print(len(data1), len(data2))
        if isLUT == 3:
            data_combined = np.vstack((data2, data1))  # Horizontally stack the two datasets
        elif isLUT == 2:  # CHFBench-21
            data_combined = data2
        else:  # LUT
            data_combined = data1
        return data_combined

    def load_chf_fluid_name(self, isLUT=3, name=None, num=None):
        import pandas as pd

        # Load processed data (filtered by num if provided)
        data_x, data_y, D_in, D_out = self.load_chf_18prop(isLUT=isLUT, num=num)
        origin = self.load_chf_origin(isLUT=isLUT, num=num)

        def _read_csv_safe(path, skiprows):
            try:
                return pd.read_csv(path, skiprows=skiprows, encoding='utf-8')
            except UnicodeDecodeError:
                return pd.read_csv(path, skiprows=skiprows, encoding='latin1')

        name1 = 'table-2006-250313-origin-noname.csv'
        name2 = 'YK-250806-origin.csv'

        df1 = _read_csv_safe(self.root_path + name1, skiprows=[1])
        df2 = _read_csv_safe(self.root_path + name2, skiprows=[1])
        df1_info = df1.iloc[:, :5]
        df2_info = df2.iloc[:, :5]

        # Filter df2_info by num to keep consistency
        if num is not None:
            a, b = num
            df2_info = df2_info[(df2_info['Category'] == a) & (df2_info['Number'] == b)]

        # Merge info (first 5 columns) with origin data
        if isLUT == 3:
            df_info = pd.concat([df2_info, df1_info], ignore_index=True)
        elif isLUT == 2:
            df_info = df2_info
        else:
            df_info = df1_info

        # Check row count consistency
        if len(df_info) != len(data_x):
            raise ValueError(f"Metadata and data_x length mismatch: {len(df_info)} vs {len(data_x)}")

        # Merge first 5 columns with data
        df_combined = pd.concat([df_info.reset_index(drop=True), pd.DataFrame(data_x)], axis=1)
        df_combined['target'] = data_y

        # Build filter masks
        mask_fluid = pd.Series([True] * len(df_combined))
        mask_num = pd.Series([True] * len(df_combined))

        if name is not None:
            if isinstance(name, str):
                name = [name]
            name_lower = [n.lower() for n in name]
            mask_fluid = df_combined['Fluid'].str.lower().isin(name_lower)

        if num is not None:
            a, b = num
            mask_num = (df_combined['Category'] == a) & (df_combined['Number'] == b)

        final_mask = mask_fluid & mask_num
        if not final_mask.any():
            raise ValueError(f"No data found for fluid(s)={name} with num={num} (Category, Number)")

        df_selected = df_combined[final_mask]
        origin_filtered = origin[final_mask.to_numpy()]

        # Split data
        data_filtered = df_selected.iloc[:, 5:]  # drop first 5 columns
        data_x_new = data_filtered.drop(columns='target').to_numpy(dtype=NP_DTYPE)
        data_y_new = data_filtered[['target']].to_numpy(dtype=NP_DTYPE)
        fluid_names = df_selected['Fluid'].tolist()

        return data_x_new, data_y_new, D_in, D_out, origin_filtered, fluid_names

    def get_TraValbyRate(self, rate, seed):
        np.random.seed(seed)  # set random seed
        dataset_size = len(self.x_data)  # dataset size and split point
        split_idx = int(np.floor(rate * dataset_size))
        indices = np.arange(dataset_size)  # random indices
        np.random.shuffle(indices)
        train_indices, val_indices = indices[:split_idx], indices[split_idx:]  # split indices
        X_train, X_val = self.x_data[train_indices], self.x_data[val_indices]  # split data
        y_train, y_val = self.y_data[train_indices], self.y_data[val_indices]

        X_train, y_train = torch.tensor(X_train, dtype=TORCH_DTYPE), torch.tensor(y_train, dtype=TORCH_DTYPE)
        X_val, y_val = torch.tensor(X_val, dtype=TORCH_DTYPE), torch.tensor(y_val, dtype=TORCH_DTYPE)

        X_train = X_train.to(self.device)
        X_val = X_val.to(self.device)
        y_train = y_train.to(self.device)
        y_val = y_val.to(self.device)

        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)

        train_dl = DataLoader(train_dataset, batch_size=len(train_dataset), shuffle=True)
        vali_dl = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)

        return X_train, y_train, X_val, y_val, train_dl, vali_dl

    def load_chf_18prop(self, num=None, isLUT=3):
        name1 = 'table-2006-250313-18prop-csv.csv'
        name2 = 'YK-250806-18prop-csv.csv'
        data1 = self._load_csv(self.root_path + name1)
        data2 = self._load_csv_num(self.root_path + name2, num=num)
        print(len(data1), len(data2))
        if isLUT == 3:
            data_combined = np.vstack((data2, data1))  # Horizontally stack the two datasets
        elif isLUT == 2:
            data_combined = data2
        else:
            data_combined = data1

        data_x = data_combined[:, :-3]  # All columns except the last one for features
        data_y = data_combined[:, [-1]]  # The last column for labels

        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh,
        # 9cpf, 10cpg, 11kf, 12kg, 13eta, 14G, 15g, 16d(rhof/rhog)/dP, 17dTsat/dP], 16Bo*
        D_in = np.array([[+1, +1, -3, -3, -3, -1, -1, +2, +2, +2, +2, +1, +1, +0, -2, +1, +1, +1],  # L (m)
                      [+0, +0, +1, +1, +1, +1, +1, +0, +0, +0, +0, +1, +1, +1, +1, +0, -1, -1],  # M (kg)
                      [+0, +0, +0, +0, +0, -1, -1, -2, -2, -2, -2, -3, -3, -2, -1, -2, +2, +2],  # T (s)
                      [+0, +0, +0, +0, +0, +0, +0, +0, +0, -1, -1, -1, -1, +0, +0, +0, +0, +1],  # Theta (K)
                      [+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7]])  # Num (-)
        D_in = D_in[[0, 1, 2, 3], :]
        D_out = np.array([[0.],
                          [0.],
                          [0.],
                          [0.]])
        return data_x, data_y, D_in, D_out