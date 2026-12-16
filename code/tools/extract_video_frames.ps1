param(
    [Parameter(Mandatory=$true)][string]$VideoPath,
    [Parameter(Mandatory=$true)][string]$OutDir
)
Add-Type -AssemblyName PresentationCore,WindowsBase
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$mp = New-Object System.Windows.Media.MediaPlayer
$mp.ScrubbingEnabled = $true
$mp.Volume = 0
$opened = $false
$mp.Add_MediaOpened({ $script:opened = $true })
$full = (Resolve-Path $VideoPath).Path
$mp.Open([Uri]$full)

$sw = [Diagnostics.Stopwatch]::StartNew()
while (-not $opened -and $sw.ElapsedMilliseconds -lt 6000) {
    [System.Windows.Threading.Dispatcher]::CurrentDispatcher.Invoke([Action]{}, [System.Windows.Threading.DispatcherPriority]::Background)
    Start-Sleep -Milliseconds 30
}

if (-not $opened -or -not $mp.NaturalDuration.HasTimeSpan) {
    Write-Error "Failed to open video: $full"
    exit 1
}

$dur = $mp.NaturalDuration.TimeSpan.TotalSeconds
$w = [int]$mp.NaturalVideoWidth
$h = [int]$mp.NaturalVideoHeight
if ($w -le 0) { $w = 360 }
if ($h -le 0) { $h = 450 }

$candidates = @(0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 7.5, ($dur * 0.7), [Math]::Max(0.0, $dur - 0.5))
$times = $candidates | Where-Object { $_ -ge 0 -and $_ -le $dur } | ForEach-Object { [Math]::Round($_, 2) } | Sort-Object -Unique
if ($times.Count -gt 8) {
    $times = $times[0..7]
}

$idx = 0
foreach ($t in $times) {
    $mp.Position = [TimeSpan]::FromSeconds($t)
    Start-Sleep -Milliseconds 200
    [System.Windows.Threading.Dispatcher]::CurrentDispatcher.Invoke([Action]{}, [System.Windows.Threading.DispatcherPriority]::Background)
    $dv = New-Object System.Windows.Media.DrawingVisual
    $dc = $dv.RenderOpen()
    $dc.DrawVideo($mp, (New-Object System.Windows.Rect(0, 0, $w, $h)))
    $dc.Close()
    $rtb = New-Object System.Windows.Media.Imaging.RenderTargetBitmap($w, $h, 96, 96, [System.Windows.Media.PixelFormats]::Pbgra32)
    $rtb.Render($dv)
    $enc = New-Object System.Windows.Media.Imaging.JpegBitmapEncoder
    $enc.Frames.Add([System.Windows.Media.Imaging.BitmapFrame]::Create($rtb))
    $outPath = Join-Path $OutDir ("frame_{0:D2}_{1:F2}.jpg" -f $idx, $t)
    $fs = [IO.File]::Create($outPath)
    $enc.Save($fs)
    $fs.Close()
    $idx++
}
$mp.Close()
Write-Output ("DURATION=" + [Math]::Round($dur, 2))
