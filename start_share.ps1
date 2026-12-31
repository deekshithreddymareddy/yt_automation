param(
    [Parameter(Mandatory=$true)]
    [string]$PublicUrl
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$origin = [Uri]$PublicUrl
if ($origin.Scheme -ne 'https' -or $origin.Host -notlike '*.devtunnels.ms' -or
    $origin.UserInfo -or -not $origin.IsDefaultPort -or $origin.AbsolutePath -ne '/' -or
    $origin.Query -or $origin.Fragment) {
    throw 'Supply the exact HTTPS Forwarded Address from VS Code Ports.'
}
$env:LOCAL_SHORTS_PUBLIC_ORIGIN = $origin.GetLeftPart([UriPartial]::Authority)
Write-Host "Serving Local Shorts for $env:LOCAL_SHORTS_PUBLIC_ORIGIN"
Write-Host 'Forward only port 8000 in VS Code. Keep Ollama on private port 11434.'
# Dev Tunnels rewrites Host/Origin to localhost. Keep the internal HTTP scheme
# consistent; the public origin is explicitly allowed and SEO cookies are Secure.
& '.\.venv\Scripts\python.exe' -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log --no-proxy-headers
exit $LASTEXITCODE
