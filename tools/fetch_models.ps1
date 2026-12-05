# Ручная загрузка ONNX-моделей tiny-vanya v0.4.12 (приложение делает это само).
$ErrorActionPreference = 'Stop'
$rev = 'v0.4.12'
$dest = Join-Path $PSScriptRoot '..\models\onnx'
New-Item -ItemType Directory -Force -Path $dest | Out-Null

$files = @(
  @{ Name = 'm1.onnx'; Sha = '91c131aef9ea12692d0159130102e3f4be7903c83f5d8403faf20fee924af1f7'; Size = 149805497 },
  @{ Name = 'm1.json'; Sha = '207c6fda01ca01edd05cda434178994d8c9d5801816ad0feb36832089979da56'; Size = 4555279 },
  @{ Name = 'f1.onnx'; Sha = 'a18f51254af1ee68d73e4294764b6d4f819de4d5079a2d3beb517fd85be01dc6'; Size = 149805497 },
  @{ Name = 'f1.json'; Sha = '8c9d12916a86f21d6bc6b80b374946bf3542b1cd02f583adff68df86dfd25e22'; Size = 4555279 }
)

foreach ($f in $files) {
  $target = Join-Path $dest $f.Name
  if ((Test-Path $target) -and ((Get-Item $target).Length -eq $f.Size)) {
    Write-Host "$($f.Name): уже есть"
    continue
  }
  $url = "https://huggingface.co/region23/tiny-vanya/resolve/$rev/onnx/$($f.Name)"
  Write-Host "$($f.Name): загрузка..."
  Invoke-WebRequest -Uri $url -OutFile $target
  $actual = (Get-FileHash -Algorithm SHA256 $target).Hash.ToLowerInvariant()
  if ($actual -ne $f.Sha) {
    Remove-Item $target -Force
    throw "SHA256 не совпал для $($f.Name), файл удалён"
  }
  Write-Host "$($f.Name): OK"
}
Write-Host 'Готово. Модели лежат в' $dest
