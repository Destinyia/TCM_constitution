# 中文乱码解决方案 - 快速指南

## 🚀 快速开始（推荐）

### 方法1：使用启动脚本（最简单）

**Windows CMD用户：**
```cmd
start_env.bat
```

**PowerShell用户：**
```powershell
.\start_env.ps1
```

这会自动：
- ✅ 设置UTF-8编码
- ✅ 激活conda cv环境
- ✅ 显示环境信息

### 方法2：VSCode集成终端（推荐开发使用）

已创建 `.vscode/settings.json` 配置文件，重启VSCode后：
- 新终端会自动激活cv环境
- 自动设置UTF-8编码
- 中文正常显示

### 方法3：手动设置（临时）

**PowerShell：**
```powershell
chcp 65001
$env:PYTHONIOENCODING = "utf-8"
conda activate cv
```

**CMD：**
```cmd
chcp 65001
set PYTHONIOENCODING=utf-8
conda activate cv
```

## 🧪 测试编码

运行测试脚本验证配置：
```bash
python test_encoding.py
```

如果看到中文正常显示，说明配置成功！

## 📝 文件说明

| 文件 | 用途 |
|------|------|
| `start_env.bat` | CMD启动脚本 |
| `start_env.ps1` | PowerShell启动脚本 |
| `test_encoding.py` | 编码测试脚本 |
| `.vscode/settings.json` | VSCode配置 |
| `ENCODING_FIX.md` | 详细解决方案文档 |

## ⚡ 常见问题

**Q: PowerShell脚本无法运行？**
```powershell
# 以管理员身份运行
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**Q: conda命令找不到？**
- 确保Anaconda已安装
- 重启终端
- 检查环境变量

**Q: 仍然乱码？**
- 确保文件保存为UTF-8编码
- 运行 `test_encoding.py` 检查配置
- 查看 `ENCODING_FIX.md` 获取更多方案

## 🎯 推荐工作流程

1. **首次使用**：运行 `start_env.bat` 或 `start_env.ps1`
2. **VSCode开发**：重启VSCode，使用集成终端
3. **验证配置**：运行 `python test_encoding.py`
4. **开始工作**：运行项目脚本

现在可以正常显示中文了！🎉


