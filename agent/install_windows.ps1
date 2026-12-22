# Run once in a normal (non-admin) PowerShell as the user who owns the repo clone.
# 1) setx COUNCIL_GH_TOKEN "<fine-grained token>"   then sign out and in once
# 2) powershell -ExecutionPolicy Bypass -File agent\install_windows.ps1 -PythonExe C:\path\to\.venv\Scripts\python.exe
param([string]$PythonExe = (Get-Command python).Source)
$script = Join-Path $PSScriptRoot "agentd.py"
$action = New-ScheduledTaskAction -Execute $PythonExe -Argument "`"$script`"" -WorkingDirectory (Split-Path $PSScriptRoot)
$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName "CouncilAgent" -Action $action -Trigger $trigger -Settings $settings -Force
Start-ScheduledTask -TaskName "CouncilAgent"
