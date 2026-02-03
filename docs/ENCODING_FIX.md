# 解决Windows命令行中文乱码问题

## 问题说明
在Windows PowerShell/CMD中运行Python脚本时，中文显示为乱码。

## 解决方案

### 方案1：设置环境变量（推荐）

创建一个启动脚本，自动设置编码并激活conda环境。

#### 1. 创建PowerShell启动脚本

在项目根目录创建 `start_env.ps1`:

```powershell
# 设置控制台编码为UTF-8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
chcp 65001

# 激活conda环境
conda activate cv

# 显示环境信息
Write-Host "================================" -ForegroundColor Green
Write-Host "环境已配置完成" -ForegroundColor Green
Write-Host "================================" -ForegroundColor Green
Write-Host "Python编码: UTF-8"
Write-Host "Conda环境: cv"
Write-Host "当前目录: $PWD"
Write-Host ""
Write-Host "可以开始运行Python脚本了！" -ForegroundColor Yellow
Write-Host ""
```

使用方法：
```powershell
# 在PowerShell中运行
.\start_env.ps1
```

#### 2. 创建CMD启动脚本

在项目根目录创建 `start_env.bat`:

```batch
@echo off
REM 设置控制台编码为UTF-8
chcp 65001 >nul

REM 设置Python编码
set PYTHONIOENCODING=utf-8

REM 激活conda环境
call conda activate cv

echo ================================
echo 环境已配置完成
echo ================================
echo Python编码: UTF-8
echo Conda环境: cv
echo 当前目录: %CD%
echo.
echo 可以开始运行Python脚本了！
echo.
```

使用方法：
```cmd
# 在CMD中运行
start_env.bat
```

### 方案2：修改Python脚本

在每个Python脚本开头添加编码设置：

```python
# -*- coding: utf-8 -*-
import sys
import io

# 设置标准输出编码为UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 其余代码...
```

### 方案3：配置PowerShell配置文件（永久生效）

1. 打开PowerShell配置文件：
```powershell
notepad $PROFILE
```

2. 添加以下内容：
```powershell
# 设置UTF-8编码
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
chcp 65001 >$null

# 自动激活conda环境（可选）
# conda activate cv
```

3. 保存并重启PowerShell

### 方案4：使用Windows Terminal（推荐）

1. 安装Windows Terminal（从Microsoft Store）

2. 配置settings.json：
```json
{
    "profiles": {
        "list": [
            {
                "name": "Python CV Environment",
                "commandline": "powershell.exe -NoExit -Command \"& {chcp 65001; $env:PYTHONIOENCODING='utf-8'; conda activate cv}\"",
                "startingDirectory": "D:/workspace/DM/constitution",
                "icon": "🐍"
            }
        ]
    }
}
```

## 自动激活conda环境

### 方法1：修改conda配置

```bash
# 设置默认环境
conda config --set auto_activate_base false
conda config --set changeps1 true
```

### 方法2：创建快捷方式

1. 右键桌面 -> 新建 -> 快捷方式
2. 目标位置：
```
C:\Windows\System32\cmd.exe /K "chcp 65001 && set PYTHONIOENCODING=utf-8 && conda activate cv && cd /d D:\workspace\DM\constitution"
```
3. 命名为"Python CV环境"

### 方法3：VSCode集成终端配置

在 `.vscode/settings.json` 中添加：

```json
{
    "terminal.integrated.env.windows": {
        "PYTHONIOENCODING": "utf-8"
    },
    "terminal.integrated.defaultProfile.windows": "PowerShell",
    "terminal.integrated.profiles.windows": {
        "PowerShell": {
            "source": "PowerShell",
            "args": [
                "-NoExit",
                "-Command",
                "chcp 65001; $env:PYTHONIOENCODING='utf-8'; conda activate cv"
            ]
        }
    }
}
```

## 测试脚本

创建 `test_encoding.py` 测试编码是否正确：

```python
# -*- coding: utf-8 -*-
import sys

print("="*50)
print("编码测试")
print("="*50)
print(f"系统默认编码: {sys.getdefaultencoding()}")
print(f"标准输出编码: {sys.stdout.encoding}")
print(f"文件系统编码: {sys.getfilesystemencoding()}")
print("")
print("中文测试：")
print("  - 您好，世界！")
print("  - 体质问卷数据处理")
print("  - 数据扩充方案")
print("")
print("如果上面的中文显示正常，说明编码配置成功！")
print("="*50)
```

运行测试：
```bash
python test_encoding.py
```

## 推荐配置流程

1. **立即使用**：运行 `start_env.bat` 或 `start_env.ps1`
2. **长期使用**：配置PowerShell配置文件或使用Windows Terminal
3. **VSCode开发**：配置VSCode集成终端

## 常见问题

### Q1: 仍然显示乱码？
A: 确保：
- 文件保存为UTF-8编码
- 运行了 `chcp 65001`
- 设置了 `PYTHONIOENCODING=utf-8`

### Q2: conda命令找不到？
A: 确保：
- Anaconda已正确安装
- 环境变量中包含conda路径
- 重启终端

### Q3: PowerShell脚本无法运行？
A: 以管理员身份运行PowerShell：
```powershell
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```


