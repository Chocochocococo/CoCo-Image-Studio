# MOSS-Image（官方的模型與管線，原封不動）

MOSS-Image 的 DiT、排程器與文生圖管線官方只放在模型庫裡（`trust_remote_code` 的自訂管線），diffusers 套件裡沒有。
這個檔案是從官方模型庫原封不動抄來的，CoCo 不連網執行遠端程式碼。

| 檔案 | 來源 |
|---|---|
| `pipeline_moss_image.py` | `OpenMOSS-Team/MOSS-Image-SFT` 的 `pipeline_moss_image.py`（Base 版那份逐位元相同） |

- 來源：https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT ，revision `f972bd4b4b9e3852133cc5da954d87bc32cd8fb9`
  （2026-11-10 取得；SHA256 `1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31`）
- 授權：Apache License 2.0（模型庫的 LICENSE：「The model weights and bundled inference code are released under the
  Apache License, Version 2.0」），著作權屬 OpenMOSS／MOSI.AI
- 改過的地方：沒有。

CoCo 怎麼用它見 `core/moss.py`：模型類別（`MOSSImageTransformer`）直接用；去噪迴圈 CoCo 自己寫（要接取樣器、進度、
img2img 與局部重繪），`tests/test_moss.py` 拿這個檔的 `MOSSImagePipeline.__call__` 當對照，同 seed 逐位元相同。
