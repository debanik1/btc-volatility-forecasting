
[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$Run)

$ErrorActionPreference = 'Stop'
$taskSource = if ($PSCommandPath) { Get-Content -LiteralPath $PSCommandPath -Raw -Encoding UTF8 } else { $MyInvocation.MyCommand.Definition }
$taskOldCulture = [Threading.Thread]::CurrentThread.CurrentCulture
[Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture

try {
    if (-not (Test-Path -LiteralPath $Run -PathType Container)) { throw "Missing source run: $Run" }
    $taskStatus = Get-Content -LiteralPath (Join-Path $Run 'status.json') -Raw | ConvertFrom-Json
    if ($taskStatus.status -ne 'SUCCESS') { throw 'Source experiment is not marked SUCCESS.' }
    $taskManifest = Get-Content -LiteralPath (Join-Path $Run 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($taskName in @('predictions.csv', 'scores.csv')) {
        $taskEntry = @($taskManifest.outputs | Where-Object { $_.path.Replace('\','/') -eq $taskName })
        $taskHash = (Get-FileHash -LiteralPath (Join-Path $Run $taskName) -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($taskEntry.Count -ne 1 -or $taskEntry[0].sha256 -ne $taskHash) { throw "Source hash mismatch: $taskName" }
    }
    function Read-LeeNumber([object]$Value) {
        $taskNumber = [double]::Parse([string]$Value, [Globalization.CultureInfo]::InvariantCulture)
        if ([double]::IsNaN($taskNumber) -or [double]::IsInfinity($taskNumber)) { throw 'Nonfinite input value.' }
        return $taskNumber
    }
    function Get-LeeQLike([double]$Actual, [double]$Forecast) {
        if ($Actual -le 0 -or $Forecast -le 0) { throw 'Variance values must be positive.' }
        $taskRatio = $Actual / $Forecast
        return [Math]::Max(0.0, $taskRatio - [Math]::Log($taskRatio) - 1.0)
    }
    $taskRows = New-Object 'System.Collections.Generic.List[object]'
    foreach ($taskRow in (Import-Csv -LiteralPath (Join-Path $Run 'predictions.csv'))) {
        if ($taskRow.scored_common -ne 'True') { continue }
        $taskDate = ([string]$taskRow.target_date).Substring(0,10)
        if ([int]$taskDate.Substring(0,4) -lt 2024) { continue }
        $taskActual = Read-LeeNumber $taskRow.actual_RV
        $taskHAR = Read-LeeNumber $taskRow.HAR_reference
        $taskRecency = Read-LeeNumber $taskRow.HAR_event_recency
        $taskLate = Read-LeeNumber $taskRow.HAR_late_RV
        $taskHARLoss = Get-LeeQLike $taskActual $taskHAR
        $taskRecencyLoss = Get-LeeQLike $taskActual $taskRecency
        $taskLateLoss = Get-LeeQLike $taskActual $taskLate
        $taskRows.Add([pscustomobject][ordered]@{
            date = $taskDate
            actual_vol_pct = 100 * [Math]::Sqrt($taskActual)
            HAR_forecast_vol_pct = 100 * [Math]::Sqrt($taskHAR)
            recency_forecast_vol_pct = 100 * [Math]::Sqrt($taskRecency)
            late_RV_forecast_vol_pct = 100 * [Math]::Sqrt($taskLate)
            HAR_QLIKE = $taskHARLoss
            recency_QLIKE = $taskRecencyLoss
            late_RV_QLIKE = $taskLateLoss
            late_RV_gain = $taskHARLoss - $taskLateLoss
            event_recency_gain = $taskHARLoss - $taskRecencyLoss
        })
    }
    $taskRows = @($taskRows | Sort-Object date)
    $taskN = $taskRows.Count
    if ($taskN -lt 31) { throw 'Too few evaluation dates.' }
    for ($taskI = 1; $taskI -lt $taskN; $taskI++) {
        $taskPrevious = [DateTime]::ParseExact($taskRows[$taskI-1].date, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
        $taskCurrent = [DateTime]::ParseExact($taskRows[$taskI].date, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
        if (($taskCurrent - $taskPrevious).Days -ne 1) { throw 'Evaluation dates have a gap or duplicate.' }
    }
    $taskScores = Import-Csv -LiteralPath (Join-Path $Run 'scores.csv')
    foreach ($taskPair in @(@('HAR_reference','HAR_QLIKE'), @('HAR_event_recency','recency_QLIKE'), @('HAR_late_RV','late_RV_QLIKE'))) {
        $taskSaved = @($taskScores | Where-Object { $_.period -eq 'evaluation_2024_onward' -and $_.model -eq $taskPair[0] })
        $taskMean = [double](($taskRows | Measure-Object -Property $taskPair[1] -Average).Average)
        if ($taskSaved.Count -ne 1) { throw 'Source score row is missing or duplicated.' }
        $taskExpected = Read-LeeNumber $taskSaved[0].QLIKE
        if ([Math]::Abs($taskMean - $taskExpected) -gt 1e-8) { throw "Recomputed score mismatch: $($taskPair[0])" }
        if ([int]$taskSaved[0].n -ne $taskN) { throw 'Source score date count differs.' }
    }
    $taskSummary = New-Object 'System.Collections.Generic.List[object]'
    foreach ($taskColumn in @('late_RV_gain','event_recency_gain')) {
        $taskValues = @($taskRows | ForEach-Object { [double]$_.PSObject.Properties[$taskColumn].Value })
        $taskTotal = [double](($taskValues | Measure-Object -Sum).Sum)
        $taskAbsTotal = [double](($taskValues | ForEach-Object { [Math]::Abs($_) } | Measure-Object -Sum).Sum)
        $taskAbsTop5 = [double](($taskValues | ForEach-Object { [Math]::Abs($_) } | Sort-Object -Descending | Select-Object -First 5 | Measure-Object -Sum).Sum)
        $taskMaximum = [double](($taskValues | Measure-Object -Maximum).Maximum)
        $taskMinimum = [double](($taskValues | Measure-Object -Minimum).Minimum)
        $taskShare = if ($taskAbsTotal -gt 0) { 100 * $taskAbsTop5 / $taskAbsTotal } else { 0.0 }
        $taskSummary.Add([pscustomobject][ordered]@{
            comparison = $taskColumn
            n = $taskN
            mean_loss_improvement = $taskTotal / $taskN
            positive_day_pct = 100 * @($taskValues | Where-Object { $_ -gt 0 }).Count / $taskN
            top5_share_of_absolute_differences_pct = $taskShare
            min_leave_one_day_out_mean = ($taskTotal - $taskMaximum) / ($taskN - 1)
            max_leave_one_day_out_mean = ($taskTotal - $taskMinimum) / ($taskN - 1)
        })
    }
    $taskWindows = New-Object 'System.Collections.Generic.List[object]'
    for ($taskI = 0; $taskI -le $taskN - 30; $taskI++) {
        $taskBlock = @($taskRows[$taskI..($taskI+29)])
        $taskWindows.Add([pscustomobject][ordered]@{
            start_date = $taskRows[$taskI].date
            end_date = $taskRows[$taskI+29].date
            late_RV_mean_gain = [double](($taskBlock | Measure-Object late_RV_gain -Average).Average)
            event_recency_mean_gain = [double](($taskBlock | Measure-Object event_recency_gain -Average).Average)
        })
    }
    $taskStamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')
    $taskOutput = Join-Path $Run "reviews\influence_$taskStamp"
    [IO.Directory]::CreateDirectory($taskOutput) | Out-Null
    $taskEncoding = New-Object System.Text.UTF8Encoding($false)
    [IO.File]::WriteAllText((Join-Path $taskOutput 'Audit-LeeLossInfluence.ps1'), $taskSource, $taskEncoding)
    $taskProject = Split-Path (Split-Path $Run -Parent) -Parent
    $taskScriptDir = Join-Path $taskProject 'scripts'
    [IO.Directory]::CreateDirectory($taskScriptDir) | Out-Null
    [IO.File]::WriteAllText((Join-Path $taskScriptDir 'Audit-LeeLossInfluence.ps1'), $taskSource, $taskEncoding)
    $taskRows | Export-Csv -LiteralPath (Join-Path $taskOutput 'daily_losses.csv') -NoTypeInformation -Encoding UTF8
    $taskSummary | Export-Csv -LiteralPath (Join-Path $taskOutput 'influence_summary.csv') -NoTypeInformation -Encoding UTF8
    $taskWindows | Export-Csv -LiteralPath (Join-Path $taskOutput 'rolling_30day_gains.csv') -NoTypeInformation -Encoding UTF8
    $taskBest = @($taskRows | Sort-Object late_RV_gain -Descending | Select-Object -First 10)
    $taskWorst = @($taskRows | Sort-Object late_RV_gain | Select-Object -First 10)
    $taskBest | Export-Csv -LiteralPath (Join-Path $taskOutput 'largest_late_RV_gains.csv') -NoTypeInformation -Encoding UTF8
    $taskWorst | Export-Csv -LiteralPath (Join-Path $taskOutput 'largest_late_RV_losses.csv') -NoTypeInformation -Encoding UTF8
    $taskNote = 'Positive gain means the candidate has lower QLIKE than the original HAR. Absolute-difference concentration measures the size of both favorable and unfavorable contributions. Leave-one-day-out values and overlapping 30-day windows are descriptive influence diagnostics. They do not replace the original all-date evaluation, confidence intervals, or model rankings.'
    $taskHTML = '<!doctype html><html><meta charset="utf-8"><title>Lee: loss influence</title><style>body{font:15px system-ui;max-width:1250px;margin:30px auto;padding:20px}section{overflow:auto}td,th{padding:7px;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:12px}p{line-height:1.6}</style><h1>Forecast loss influence</h1><p>' + $taskNote + '</p>'
    foreach ($taskSection in @(@('Summary',$taskSummary.ToArray()), @('Largest late-RV gains',$taskBest), @('Largest late-RV losses',$taskWorst))) {
        $taskHTML += '<h2>' + $taskSection[0] + '</h2><section>' + (($taskSection[1] | ConvertTo-Html -Fragment) -join [Environment]::NewLine) + '</section>'
    }
    [IO.File]::WriteAllText((Join-Path $taskOutput 'report.html'), $taskHTML + '</html>', $taskEncoding)
    $taskLines = New-Object 'System.Collections.Generic.List[string]'
    $taskLines.Add('BTC LOSS-INFLUENCE AUDIT COMPLETED')
    $taskLines.Add('Original scores reproduced: PASS')
    $taskLines.Add('')
    $taskLines.Add('INFLUENCE SUMMARY')
    foreach ($taskLine in ($taskSummary | ConvertTo-Csv -NoTypeInformation)) { $taskLines.Add($taskLine) }
    foreach ($taskSection in @(@('LARGEST LATE-RV GAINS',$taskBest), @('LARGEST LATE-RV LOSSES',$taskWorst))) {
        $taskLines.Add(''); $taskLines.Add($taskSection[0])
        foreach ($taskLine in ($taskSection[1] | Select-Object date,actual_vol_pct,HAR_forecast_vol_pct,late_RV_forecast_vol_pct,HAR_QLIKE,late_RV_QLIKE,late_RV_gain | ConvertTo-Csv -NoTypeInformation)) { $taskLines.Add($taskLine) }
    }
    $taskLines.Add('');$taskLines.Add('WORST 30-DAY PERIOD FOR THE LATE-RV MODEL')
    foreach ($taskLine in ($taskWindows | Sort-Object late_RV_mean_gain | Select-Object -First 1 | ConvertTo-Csv -NoTypeInformation)) { $taskLines.Add($taskLine) }
    $taskLines.Add('');$taskLines.Add($taskNote);$taskLines.Add('REPORT: ' + (Join-Path $taskOutput 'report.html'))
    [IO.File]::WriteAllLines((Join-Path $taskOutput 'summary.txt'), [string[]]$taskLines, $taskEncoding)
    $taskConfig = [ordered]@{ source_run=$Run; prediction_sha256=(Get-FileHash -LiteralPath (Join-Path $Run 'predictions.csv') -Algorithm SHA256).Hash.ToLowerInvariant(); evaluation_dates=$taskN; note=$taskNote }
    [IO.File]::WriteAllText((Join-Path $taskOutput 'config.json'), ($taskConfig | ConvertTo-Json -Depth 5), $taskEncoding)
    $taskLines | ForEach-Object { Write-Output $_ }
} finally {
    [Threading.Thread]::CurrentThread.CurrentCulture = $taskOldCulture
}
