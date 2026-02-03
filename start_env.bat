@echo off
REM ========================================
REM 体质问卷数据处理环境启动脚本
REM ========================================

REM 设置控制台编码为UTF-8
chcp 65001 >nul

REM 设置Python编码环境变量
set PYTHONIOENCODING=utf-8

REM 激活conda cv虚拟环境
echo 正在激活conda cv环境...
call conda activate cv

REM 显示环境信息
echo.
echo ========================================
echo 环境配置完成！
echo ========================================
echo [√] 控制台编码: UTF-8 (65001)
echo [√] Python编码: UTF-8
echo [√] Conda环境: cv
echo [√] 当前目录: %CD%
echo ========================================
echo.
echo 可用命令:
echo   - python convert_questionnaire.py    (测试问卷转换)
echo   - python quick_convert.py            (快速转换工具)
echo   - python data_augmentation.py        (数据扩充)
echo   - python visualization.py            (可视化分析)
echo.
echo 开始工作吧！
echo.

REM 保持窗口打开
cmd /k


