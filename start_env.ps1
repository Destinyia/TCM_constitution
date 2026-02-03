# ========================================
# 体质问卷数据处理环境启动脚本 (PowerShell)
# ========================================

# 设置控制台编码为UTF-8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
chcp 65001 | Out-Null

# 激活conda cv虚拟环境
Write-Host "正在激活conda cv环境..." -ForegroundColor Yellow
conda activate cv

# 显示环境信息
Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "环境配置完成！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host "[√] 控制台编码: UTF-8 (65001)" -ForegroundColor Cyan
Write-Host "[√] Python编码: UTF-8" -ForegroundColor Cyan
Write-Host "[√] Conda环境: cv" -ForegroundColor Cyan
Write-Host "[√] 当前目录: $PWD" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "可用命令:" -ForegroundColor Yellow
Write-Host "  - python convert_questionnaire.py    (测试问卷转换)"
Write-Host "  - python quick_convert.py            (快速转换工具)"
Write-Host "  - python data_augmentation.py        (数据扩充)"
Write-Host "  - python visualization.py            (可视化分析)"
Write-Host ""
Write-Host "开始工作吧！" -ForegroundColor Magenta
Write-Host ""


