param(
    [string]$BaseUrl = "http://localhost:8000"
)

Write-Host "=== 1. Health & Ready ===" -ForegroundColor Cyan
Invoke-RestMethod -Uri "$BaseUrl/health" | ConvertTo-Json -Depth 4
Invoke-RestMethod -Uri "$BaseUrl/ready" | ConvertTo-Json -Depth 4

Write-Host "`n=== 2. Valid Prediction ===" -ForegroundColor Cyan
$validBody = '{"records":[{"tenure_months":6,"monthly_charges_usd":185.0}]}'
Invoke-RestMethod -Method Post -Uri "$BaseUrl/predict" -ContentType "application/json" -Body $validBody | ConvertTo-Json -Depth 5

Write-Host "`n=== 3. Expected 422 Validation Rejections ===" -ForegroundColor Cyan
$badPayloads = @(
    '{"records":[{"tenure_months":6,"monthly_charges_usd":185.0,"extra_field":1}]}',
    '{"records":[{"tenure_months":"6","monthly_charges_usd":185.0}]}',
    '{"records":[{"tenure_months":121,"monthly_charges_usd":185.0}]}'
)
foreach ($p in $badPayloads) {
    try {
        Invoke-RestMethod -Method Post -Uri "$BaseUrl/predict" -ContentType "application/json" -Body $p | Out-Null
    } catch {
        Write-Host "HTTP $($_.Exception.Response.StatusCode.value__) -> $p"
    }
}

Write-Host "`n=== 4. Expected 413 Oversized Payload Rejection ===" -ForegroundColor Cyan
$bigBody = '{"records":[' + (('{"tenure_months":6,"monthly_charges_usd":185.0},' * 3000).TrimEnd(',')) + ']}'
try {
    Invoke-RestMethod -Method Post -Uri "$BaseUrl/predict" -ContentType "application/json" -Body $bigBody | Out-Null
} catch {
    Write-Host "HTTP $($_.Exception.Response.StatusCode.value__) -> payload length $($bigBody.Length) bytes"
}