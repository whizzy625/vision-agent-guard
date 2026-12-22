# 个人双阈值自测文件夹（0 API 费用）

把你手机拍的 **6~10 张不同场景自拍照**放进这个文件夹，按下面简单命名：
- `normal_1.jpg`、`normal_2.jpg`：正常光线正脸
- `mask_1.jpg`：戴口罩
- `dark_1.jpg`：关灯 / 逆光
- `side_1.jpg`：45° 侧脸
- `screen_1.jpg`：对着手机屏幕里的自己翻拍

放好后在 VS Code 终端运行（**纯本地，不花一分钱 API 额度**）：
```bash
/Users/whizzy/miniconda3/envs/vlm-guard/bin/python eval/tune_thresholds.py --dir data/self_test
```
就会打印你自己的真实相似度分布，以及不同 `(low, pass)` 双阈值下的放行率和拦截率对比，直接拿去回答面试官 **“0.40 和 0.75 怎么定的？”**。
