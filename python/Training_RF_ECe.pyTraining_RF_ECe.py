# """
# ECe 预测模型 - 10折交叉验证（所有样本，不限制深度）
# NCSS + WOSIS 数据
# """

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import matplotlib as mpl

# ================= 配置 =================
# NCSS_FILE = Path(r"E:\WL_Lab\Training_model\ECe\NCSS_ECe_all_years.csv")
# WOSIS_FILE = Path(r"E:\WL_Lab\Training_model\ECe\wosis_ECe_all_years.csv")
# NCSS_FILE = Path(r"E:\WL_Lab\论文公开数据\训练数据\ec final\NCSS_ECe_all_years_fullrow_deduplicated_validation_profiles_removed.csv")
# WOSIS_FILE = Path(r"E:\WL_Lab\论文公开数据\训练数据\ec final\wosis_ECe_all_years_fullrow_deduplicated_validation_profiles_removed.csv")
NCSS_FILE = Path(r"E:\WL_Lab\论文公开数据\整理论文数据集\wosis_ECe_all_years_four_key_unique.csv")
WOSIS_FILE = Path(r"E:\WL_Lab\论文公开数据\整理论文数据集\NCSS_ECe_all_years_cross_database_duplicates_removed清洗_four_key_unique.csv")
# NCSS_FILE = Path(r"E:\WL_Lab\Global_Training_Data\WOSIS\ECe\sample_allimg_ec _wosis\wosis_ece_allimg_years.csv")
# WOSIS_FILE = Path(r"E:\WL_Lab\Global_Training_Data\ncss_labdatagpkg\output_ECe\sample_allimg_ece\ncss_ece_allimg_years.csv")

SAVE_DIR = Path(r"E:\WL_Lab\Training_model\ECe")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

TARGET = 'ECe_dSm'

# ================= 特征列表 =================
FEATURE_NAMES = [
    'B1', 'B2', 'B3', 'B4', 'B5', 'B7',
    'DVI', 'ENDVI', 'ERSSI', 'EVI',  'GARI', 'GDVI', 'GVMI', 'NDVI',
    'NLI', 'OSAVI', 'SAVI', 'SI', 'SI1', 'SI2', 'SI3', 'SI4', 'SSSI_1', 'SSSI_2',
    'elevation', 'slope', 'aspect', 'slope_length',
    'clay', 'sand', 'silt', 'wtd','hzn_top','hzn_bot',
    'skin_temp', 'soil_temp_l1', 'soil_temp_l2', 'soil_temp_l3', 'soil_temp_l4',
    'PDSI', 'soil_moisture', 'AET', 'PET', 'water_deficit'
]

# ================= 字体设置 =================
mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['axes.linewidth'] = 1.5

# ================= 读取数据 =================
print("=" * 60)
print("读取数据...")
print("=" * 60)

df_ncss = pd.read_csv(NCSS_FILE)
df_wosis = pd.read_csv(WOSIS_FILE)

print(f"NCSS 样本数: {len(df_ncss)}")
print(f"WOSIS 样本数: {len(df_wosis)}")

# 合并
df = pd.concat([df_ncss, df_wosis], ignore_index=True)
print(f"合并后样本数: {len(df)}")

# ================= 清洗数据（不限制深度）=================
all_cols = FEATURE_NAMES + [TARGET]
df_clean = df.dropna(subset=all_cols).reset_index(drop=True)
print(f"清洗后样本数: {len(df_clean)}")

X = df_clean[FEATURE_NAMES].values
y = df_clean[TARGET].values

print(f"特征数: {X.shape[1]}")
print(f"ECe 范围: {y.min():.2f} - {y.max():.2f} dS/m")
print(f"ECe 均值: {y.mean():.2f} dS/m")

# 深度信息统计
if 'hzn_top' in df_clean.columns and 'hzn_bot' in df_clean.columns:
    print(f"深度范围: {df_clean['hzn_top'].min():.0f} - {df_clean['hzn_bot'].max():.0f} cm")

# ================= 模型 =================
rf = RandomForestRegressor(
    n_estimators=400,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    n_jobs=-1,
    random_state=42
)

# ================= 10折交叉验证 =================
print("\n" + "=" * 60)
print("10折交叉验证...")
print("=" * 60)

kf = KFold(n_splits=10, shuffle=True, random_state=42)
y_pred = cross_val_predict(rf, X, y, cv=kf, n_jobs=-1)

r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
nrmse = rmse / (y.max() - y.min())

print(f"R²:   {r2:.4f}")
print(f"RMSE: {rmse:.2f} dS/m")
print(f"nRMSE: {nrmse:.3f}")

# 训练集（全量）
rf.fit(X, y)
y_train_pred = rf.predict(X)
train_r2 = r2_score(y, y_train_pred)
print(f"训练集 R²: {train_r2:.4f}")

# 过拟合差距
gap = (train_r2 - r2) * 100
print(f"过拟合差距: {gap:.2f}%")
if gap < 10:
    print("  ✅ 过拟合控制良好")
else:
    print("  ⚠️ 存在过拟合")

result_df = pd.DataFrame({
    "真实值": y,
    "预测值": y_pred
})

# 写死CSV绝对路径
CSV_OUTPUT = Path(
    r"E:\WL_Lab\Training_model\ECe\真实值_预测值.csv"
)

# 确保文件夹存在
CSV_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# 输出CSV
result_df.to_csv(
    CSV_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print(f"CSV已保存到：{CSV_OUTPUT.resolve()}")

# ================= 绘图 =================
print("\n" + "=" * 60)
print("绘制散点图...")
print("=" * 60)

fig, ax = plt.subplots(figsize=(8, 8))

xmax = max(y.max(), y_pred.max()) * 1.05

# 散点图
ax.scatter(y, y_pred, alpha=0.4, s=15, color='#4CAF50', edgecolors='none')

# 1:1 线
ax.plot([0, xmax], [0, xmax], 'r--', lw=2, label='1:1 line')

# 拟合线
sl, ic = np.polyfit(y, y_pred, 1)
xx = np.linspace(0, xmax, 300)
ax.plot(xx, sl * xx + ic, color='#2E7D32', lw=1.5, alpha=0.8, label=f'Fit: y={sl:.2f}x+{ic:.2f}')

# 坐标轴
ax.set_xlim(0, xmax)
ax.set_ylim(0, xmax)
ax.set_xlabel('Measured ECe (dS m⁻¹)', fontsize=14, fontweight='bold')
ax.set_ylabel('Predicted ECe (dS m⁻¹)', fontsize=14, fontweight='bold')
ax.set_title(f'10-Fold Cross-Validation (All Depths)\nR² = {r2:.3f}, RMSE = {rmse:.2f} dS/m',
             fontsize=13, fontweight='bold')
ax.tick_params(labelsize=11, direction='in', top=True, right=True)

# 左上角文字
ax.text(0.05, 0.95, f'R² = {r2:.2f}\nRMSE = {rmse:.2f}',
        transform=ax.transAxes, fontsize=12, fontweight='bold',
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.legend(loc='lower right', fontsize=10)

plt.tight_layout()
plt.savefig(SAVE_DIR / 'ECe_10fold_CV_all_depths.png', dpi=300, bbox_inches='tight')
plt.show()
print(f"图已保存: {SAVE_DIR / 'ECe_10fold_CV_all_depths.png'}")

# ================= 打印报告 =================
print("\n" + "=" * 60)
print("模型性能汇总")
print("=" * 60)
print(f"""
数据概况:
   - 总样本数: {len(X)}
   - 特征数: {X.shape[1]}
   - ECe 范围: {y.min():.2f} - {y.max():.2f} dS/m

10折交叉验证:
   - R²:   {r2:.4f}
   - RMSE: {rmse:.2f} dS/m
   - nRMSE: {nrmse:.3f}

训练集:
   - R²:   {train_r2:.4f}

过拟合检查:
   - 差距: {gap:.2f}%

输出文件:
   - {SAVE_DIR / 'ECe_10fold_CV_all_depths.png'}
""")




#俩采样


#
# import pandas as pd
# import numpy as np
# from pathlib import Path
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.model_selection import cross_val_predict, KFold
# from sklearn.metrics import r2_score, mean_squared_error
# import matplotlib.pyplot as plt
# import matplotlib as mpl
#
# # ================= 配置 =================
# SAVE_DIR = Path(r"E:\WL_Lab\Training_model\ECe\output_compare")
# SAVE_DIR.mkdir(parents=True, exist_ok=True)
#
# TARGET = 'ECe_dSm'
#
# FEATURE_NAMES = [
#     'B1', 'B2', 'B3', 'B4', 'B5', 'B7',
#     'DVI', 'ENDVI', 'ERSSI', 'EVI', 'EVI2', 'GARI', 'GDVI', 'GVMI', 'NDVI',
#     'NLI', 'OSAVI', 'SAVI', 'SI', 'SI1', 'SI2', 'SI3', 'SI4', 'SSSI_1', 'SSSI_2',
#     'elevation', 'slope', 'aspect', 'slope_length',
#     'clay', 'sand', 'silt', 'wtd','hzn_top','hzn_bot',
#     'skin_temp', 'soil_temp_l1', 'soil_temp_l2', 'soil_temp_l3', 'soil_temp_l4',
#     'PDSI', 'soil_moisture', 'AET', 'PET', 'water_deficit'
# ]
#
# mpl.rcParams['font.family'] = 'Times New Roman'
# mpl.rcParams['font.weight'] = 'bold'
# mpl.rcParams['axes.linewidth'] = 1.5
#
# # ================= 数据集配置 =================
# datasets = [
#     {
#         'label': 'Bare Soil Composite',
#         'ncss':  Path(r"E:\WL_Lab\Training_model\ECe\NCSS_ECe_all_years.csv"),
#         'wosis': Path(r"E:\WL_Lab\Training_model\ECe\wosis_ECe_all_years.csv"),
#     },
#     {
#         'label': 'All Images',
#         'ncss':  Path(r"E:\WL_Lab\Global_Training_Data\WOSIS\ECe\sample_allimg_ec _wosis\wosis_ece_allimg_years.csv"),
#         'wosis': Path(r"E:\WL_Lab\Global_Training_Data\ncss_labdatagpkg\output_ECe\sample_allimg_ece\ncss_ece_allimg_years.csv"),
#     }
# ]
#
# rf = RandomForestRegressor(
#     n_estimators=400,
#     max_depth=20,
#     min_samples_split=5,
#     min_samples_leaf=2,
#     max_features='sqrt',
#     n_jobs=-1,
#     random_state=42
# )
# kf = KFold(n_splits=10, shuffle=True, random_state=42)
#
# # ================= 读取+训练函数 =================
# def run_dataset(ds):
#     df = pd.concat([
#         pd.read_csv(ds['ncss']),
#         pd.read_csv(ds['wosis']),
#     ], ignore_index=True)
#
#     all_cols = FEATURE_NAMES + [TARGET]
#     df = df.dropna(subset=all_cols).reset_index(drop=True)
#
#     X = df[FEATURE_NAMES].values
#     y = df[TARGET].values
#
#     y_pred = cross_val_predict(rf, X, y, cv=kf, n_jobs=-1)
#     r2   = r2_score(y, y_pred)
#     rmse = np.sqrt(mean_squared_error(y, y_pred))
#
#     rf.fit(X, y)
#     train_r2 = r2_score(y, rf.predict(X))
#     gap = (train_r2 - r2) * 100
#
#     print(f"\n{ds['label']}:")
#     print(f"  样本数: {len(X)}, R²={r2:.4f}, RMSE={rmse:.2f} dS/m")
#     print(f"  训练集R²={train_r2:.4f}, 过拟合差距={gap:.2f}%")
#
#     return y, y_pred, r2, rmse
#
# # ================= 跑两组数据 =================
# print("=" * 60)
# print("训练两组模型...")
# print("=" * 60)
#
# results = []
# for ds in datasets:
#     y, y_pred, r2, rmse = run_dataset(ds)
#     results.append((ds['label'], y, y_pred, r2, rmse))
#
# # ================= 画对比散点图 =================
# fig, axes = plt.subplots(1, 2, figsize=(16, 8))
#
# for ax, (label, y, y_pred, r2, rmse) in zip(axes, results):
#     xmax = max(y.max(), y_pred.max()) * 1.05
#
#     ax.scatter(y, y_pred, alpha=0.4, s=15, color='#4CAF50', edgecolors='none')
#     ax.plot([0, xmax], [0, xmax], 'r--', lw=2, label='1:1 line')
#
#     sl, ic = np.polyfit(y, y_pred, 1)
#     xx = np.linspace(0, xmax, 300)
#     ax.plot(xx, sl * xx + ic, color='#2E7D32', lw=1.5, alpha=0.8,
#             label=f'Fit: y={sl:.2f}x+{ic:.2f}')
#
#     ax.set_xlim(0, xmax)
#     ax.set_ylim(0, xmax)
#     ax.set_xlabel('Measured ECe (dS m⁻¹)', fontsize=14, fontweight='bold')
#     ax.set_ylabel('Predicted ECe (dS m⁻¹)', fontsize=14, fontweight='bold')
#     ax.set_title(f'{label}\n10-Fold Cross-Validation',
#                  fontsize=13, fontweight='bold')
#     ax.tick_params(labelsize=11, direction='in', top=True, right=True)
#     ax.text(0.05, 0.95, f'R² = {r2:.2f}\nRMSE = {rmse:.2f}',
#             transform=ax.transAxes, fontsize=12, fontweight='bold',
#             verticalalignment='top',
#             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
#     ax.legend(loc='lower right', fontsize=10)
#
# plt.tight_layout()
# plt.savefig(SAVE_DIR / 'ECe_compare.png', dpi=300, bbox_inches='tight')
# plt.show()
# print(f"\n图已保存: {SAVE_DIR / 'ECe_compare.png'}")

#
#
#
# import pandas as pd
# import numpy as np
# from pathlib import Path
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.model_selection import cross_val_predict, KFold
# from sklearn.metrics import r2_score, mean_squared_error
# from xgboost import XGBRegressor
# import matplotlib.pyplot as plt
# import matplotlib as mpl
#
# # ================= 配置 =================
# NCSS_FILE  = Path(r"E:\WL_Lab\Training_model\ECe\NCSS_ECe_all_years.csv")
# WOSIS_FILE = Path(r"E:\WL_Lab\Training_model\ECe\wosis_ECe_all_years.csv")
# SAVE_DIR   = Path(r"E:\WL_Lab\Training_model\ECe\output_rf_vs_xgb")
# SAVE_DIR.mkdir(parents=True, exist_ok=True)
#
# TARGET = 'ECe_dSm'
#
# FEATURE_NAMES = [
#     'B1', 'B2', 'B3', 'B4', 'B5', 'B7',
#     'DVI', 'ENDVI', 'ERSSI', 'EVI', 'EVI2', 'GARI', 'GDVI', 'GVMI', 'NDVI',
#     'NLI', 'OSAVI', 'SAVI', 'SI', 'SI1', 'SI2', 'SI3', 'SI4', 'SSSI_1', 'SSSI_2',
#     'elevation', 'slope', 'aspect', 'slope_length',
#     'clay', 'sand', 'silt', 'wtd','hzn_top','hzn_bot',
#     'skin_temp', 'soil_temp_l1', 'soil_temp_l2', 'soil_temp_l3', 'soil_temp_l4',
#     'PDSI', 'soil_moisture', 'AET', 'PET', 'water_deficit'
# ]
#
# mpl.rcParams['font.family'] = 'Times New Roman'
# mpl.rcParams['font.weight'] = 'bold'
# mpl.rcParams['axes.linewidth'] = 1.5
#
# # ================= 读取数据 =================
# print("=" * 60)
# print("读取数据...")
# print("=" * 60)
#
# df = pd.concat([
#     pd.read_csv(NCSS_FILE),
#     pd.read_csv(WOSIS_FILE),
# ], ignore_index=True)
# print(f"合并后样本数: {len(df)}")
#
# all_cols = FEATURE_NAMES + [TARGET]
# df = df.dropna(subset=all_cols).reset_index(drop=True)
# print(f"清洗后样本数: {len(df)}")
#
# X = df[FEATURE_NAMES].values
# y = df[TARGET].values
#
# print(f"特征数: {X.shape[1]}")
# print(f"ECe 范围: {y.min():.2f} - {y.max():.2f} dS/m")
# print(f"ECe 均值: {y.mean():.2f} dS/m")
#
# # ================= 模型配置 =================
# models = [
#     {
#         'label': 'Random Forest',
#         'model': RandomForestRegressor(
#             n_estimators=400,
#             max_depth=20,
#             min_samples_split=5,
#             min_samples_leaf=2,
#             max_features='sqrt',
#             n_jobs=-1,
#             random_state=42
#         )
#     },
#     {
#         'label': 'XGBoost',
#         'model': XGBRegressor(
#             n_estimators=400,
#             max_depth=8,
#             learning_rate=0.05,
#             subsample=0.8,
#             colsample_bytree=0.8,
#             min_child_weight=5,
#             n_jobs=-1,
#             random_state=42,
#             tree_method='hist'
#         )
#     }
# ]
#
# kf = KFold(n_splits=10, shuffle=True, random_state=42)
#
# # ================= 训练+评估 =================
# print("\n" + "=" * 60)
# print("10折交叉验证...")
# print("=" * 60)
#
# results = []
# for m in models:
#     print(f"\n{m['label']}...")
#     y_pred = cross_val_predict(m['model'], X, y, cv=kf, n_jobs=-1)
#     r2    = r2_score(y, y_pred)
#     rmse  = np.sqrt(mean_squared_error(y, y_pred))
#     nrmse = rmse / (y.max() - y.min())
#
#     m['model'].fit(X, y)
#     train_r2 = r2_score(y, m['model'].predict(X))
#     gap = (train_r2 - r2) * 100
#
#     print(f"  CV R²={r2:.4f}, RMSE={rmse:.2f} dS/m, nRMSE={nrmse:.3f}")
#     print(f"  训练集R²={train_r2:.4f}, 过拟合差距={gap:.2f}%")
#
#     results.append((m['label'], y, y_pred, r2, rmse))
#
# # ================= 画对比散点图 =================
# fig, axes = plt.subplots(1, 2, figsize=(16, 8))
#
# for ax, (label, y, y_pred, r2, rmse) in zip(axes, results):
#     xmax = max(y.max(), y_pred.max()) * 1.05
#
#     ax.scatter(y, y_pred, alpha=0.4, s=15, color='#4CAF50', edgecolors='none')
#     ax.plot([0, xmax], [0, xmax], 'r--', lw=2, label='1:1 line')
#
#     sl, ic = np.polyfit(y, y_pred, 1)
#     xx = np.linspace(0, xmax, 300)
#     ax.plot(xx, sl * xx + ic, color='#2E7D32', lw=1.5, alpha=0.8,
#             label=f'Fit: y={sl:.2f}x+{ic:.2f}')
#
#     ax.set_xlim(0, xmax)
#     ax.set_ylim(0, xmax)
#     ax.set_xlabel('Measured ECe (dS m⁻¹)', fontsize=14, fontweight='bold')
#     ax.set_ylabel('Predicted ECe (dS m⁻¹)', fontsize=14, fontweight='bold')
#     ax.set_title(f'{label}\n10-Fold Cross-Validation',
#                  fontsize=13, fontweight='bold')
#     ax.tick_params(labelsize=11, direction='in', top=True, right=True)
#     ax.text(0.05, 0.95, f'R² = {r2:.2f}\nRMSE = {rmse:.2f}',
#             transform=ax.transAxes, fontsize=12, fontweight='bold',
#             verticalalignment='top',
#             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
#     ax.legend(loc='lower right', fontsize=10)
#
# plt.tight_layout()
# plt.savefig(SAVE_DIR / 'ECe_RF_vs_XGB.png', dpi=300, bbox_inches='tight')
# plt.show()
# print(f"\n图已保存: {SAVE_DIR / 'ECe_RF_vs_XGB.png'}")


#
# import pandas as pd
# import numpy as np
# from pathlib import Path
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.model_selection import cross_val_predict, KFold
# from sklearn.metrics import r2_score, mean_squared_error
# from xgboost import XGBRegressor
# import matplotlib.pyplot as plt
# import matplotlib as mpl
#
# # ================= 配置 =================
# NCSS_FILE  = Path(r"E:\WL_Lab\Training_model\ECe\NCSS_ECe_all_years.csv")
# WOSIS_FILE = Path(r"E:\WL_Lab\Training_model\ECe\wosis_ECe_all_years.csv")
# SAVE_DIR   = Path(r"E:\WL_Lab\Training_model\ECe\output_rf_vs_xgb")
# SAVE_DIR.mkdir(parents=True, exist_ok=True)
#
# TARGET = 'ECe_dSm'
#
# FEATURE_NAMES = [
#     'B1', 'B2', 'B3', 'B4', 'B5', 'B7',
#     'DVI', 'ENDVI', 'ERSSI', 'EVI', 'EVI2', 'GARI', 'GDVI', 'GVMI', 'NDVI',
#     'NLI', 'OSAVI', 'SAVI', 'SI', 'SI1', 'SI2', 'SI3', 'SI4', 'SSSI_1', 'SSSI_2',
#     'elevation', 'slope', 'aspect', 'slope_length',
#     'clay', 'sand', 'silt', 'wtd', 'hzn_top', 'hzn_bot',
#     'skin_temp', 'soil_temp_l1', 'soil_temp_l2', 'soil_temp_l3', 'soil_temp_l4',
#     'PDSI', 'soil_moisture', 'AET', 'PET', 'water_deficit'
# ]
#
# mpl.rcParams['font.family'] = 'Times New Roman'
# mpl.rcParams['font.weight'] = 'bold'
# mpl.rcParams['axes.linewidth'] = 1.5
#
# # ================= 读取数据 =================
# df = pd.concat([
#     pd.read_csv(NCSS_FILE),
#     pd.read_csv(WOSIS_FILE),
# ], ignore_index=True)
#
# all_cols = FEATURE_NAMES + [TARGET]
# df = df.dropna(subset=all_cols).reset_index(drop=True)
# print(f"样本数: {len(df)}")
#
# X = df[FEATURE_NAMES].values
# y = df[TARGET].values
#
# # ================= 模型配置 =================
# models = [
#     {
#         'label': 'Random Forest',
#         'model': RandomForestRegressor(
#             n_estimators=400,
#             max_depth=15,
#             min_samples_split=5,
#             min_samples_leaf=2,
#             max_features='sqrt',
#             n_jobs=-1,
#             random_state=42
#         )
#     },
#     {
#         'label': 'XGBoost',
#         'model': XGBRegressor(
#             n_estimators=400,
#             max_depth=4,
#             learning_rate=0.05,
#             subsample=0.6,
#             colsample_bytree=0.6,
#             min_child_weight=10,
#             reg_alpha=1.0,
#             reg_lambda=5.0,
#             n_jobs=-1,
#             random_state=42,
#             tree_method='hist'
#         )
#     }
# ]
#
# kf = KFold(n_splits=10, shuffle=True, random_state=42)
#
# # ================= 训练+评估 =================
# results = []
# for m in models:
#     print(f"\n{m['label']}...")
#     y_pred = cross_val_predict(m['model'], X, y, cv=kf, n_jobs=-1)
#     r2   = r2_score(y, y_pred)
#     rmse = np.sqrt(mean_squared_error(y, y_pred))
#     print(f"  CV R²={r2:.4f}, RMSE={rmse:.2f} dS/m")
#     results.append({'label': m['label'], 'y': y, 'y_pred': y_pred, 'r2': r2, 'rmse': rmse})
#
# # ================= 画图 =================
# fig, axes = plt.subplots(1, 2, figsize=(16, 8))
#
# for ax, res in zip(axes, results):
#     y_true = res['y']
#     y_pred = res['y_pred']
#     r2     = res['r2']
#     rmse   = res['rmse']
#
#     xmax = max(y_true.max(), y_pred.max()) * 1.05
#
#     # 点全部绿色
#     ax.scatter(y_true, y_pred,
#                alpha=0.35, s=12,
#                color='#4CAF50',
#                edgecolors='none')
#
#     # 1:1线
#     ax.plot([0, xmax], [0, xmax], 'k--', lw=1.8)
#
#     # 拟合线
#     sl, ic = np.polyfit(y_true, y_pred, 1)
#     xx = np.linspace(0, xmax, 300)
#     ax.plot(xx, sl * xx + ic, color='#D32F2F', lw=1.5)
#
#     ax.set_xlim(0, xmax)
#     ax.set_ylim(0, xmax)
#     ax.set_xlabel('Measured ECe (dS m⁻¹)', fontsize=14, fontweight='bold')
#     ax.set_ylabel('Predicted ECe (dS m⁻¹)', fontsize=14, fontweight='bold')
#     ax.set_title(f'{res["label"]}\n10-Fold Cross-Validation',
#                  fontsize=13, fontweight='bold')
#     ax.tick_params(labelsize=11, direction='in', top=True, right=True)
#
#     # 只保留 R² 和 RMSE
#     ax.text(0.05, 0.95,
#             f'R² = {r2:.3f}\nRMSE = {rmse:.2f} dS/m',
#             transform=ax.transAxes,
#             fontsize=12, fontweight='bold',
#             verticalalignment='top',
#             bbox=dict(boxstyle='round,pad=0.4',
#                       facecolor='white', edgecolor='gray', alpha=0.85))
#
# plt.tight_layout()
# out_path = SAVE_DIR / 'ECe_RF_vs_XGB.png'
# plt.savefig(out_path, dpi=300, bbox_inches='tight')
# plt.show()
# print(f"\n图已保存: {out_path}")
