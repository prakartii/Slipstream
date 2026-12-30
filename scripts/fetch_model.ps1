# Downloads TinyStories checkpoints in llama2.c format into models\ and checks
# their SHA-256. No account or token is needed. See docs/MODELS.md.
#
# Usage: scripts\fetch_model.ps1 [260K|15M|42M|110M ...]   (default: 260K 15M)
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Models = @('260K', '15M'))

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location (Join-Path $PSScriptRoot '..')

$hf = 'https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add'
$gh = 'https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb'

function Get-Checked {
    param([string]$Url, [string]$Name, [string]$Sha256)
    $dest = Join-Path 'models' $Name
    if ((Test-Path $dest) -and ((Get-FileHash $dest -Algorithm SHA256).Hash -eq $Sha256)) {
        Write-Host "ok      $dest (already present)"
        return
    }
    Write-Host "fetch   $dest"
    Invoke-WebRequest -Uri $Url -OutFile "$dest.part" -UseBasicParsing
    $got = (Get-FileHash "$dest.part" -Algorithm SHA256).Hash
    if ($got -ne $Sha256) {
        Remove-Item "$dest.part"
        throw "checksum mismatch for ${Name}: got $got, want $Sha256"
    }
    Move-Item -Force "$dest.part" $dest
    Write-Host "ok      $dest"
}

New-Item -ItemType Directory -Force models | Out-Null
foreach ($m in $Models) {
    switch ($m) {
        '260K' {
            Get-Checked "$hf/stories260K/stories260K.bin" 'stories260K.bin' 'b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696'
            Get-Checked "$hf/stories260K/tok512.bin" 'tok512.bin' '037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312'
        }
        '15M' { Get-Checked "$hf/stories15M.bin" 'stories15M.bin' 'cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a' }
        '42M' { Get-Checked "$hf/stories42M.bin" 'stories42M.bin' '9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b' }
        '110M' { Get-Checked "$hf/stories110M.bin" 'stories110M.bin' '515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24' }
        default { throw "unknown model $m (want 260K, 15M, 42M or 110M)" }
    }
}
# The 32000-token tokenizer shared by the 15M, 42M and 110M models.
Get-Checked "$gh/tokenizer.bin" 'tokenizer.bin' '50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361'
