# Debug Session: flask-localhost-unreachable
- **Status**: [FIXED]
- **progress_status**: verified
- **Issue**: 用户反馈 http://127.0.0.1:5000 不能使用，需区分服务不可达、页面异常与对话接口异常。
- **Evidence Source**: PowerShell 端口/进程/HTTP 运行时探测

## Reproduction Steps
1. 检查本机 5000 端口监听状态。
2. 请求首页、知识库统计及对话接口。
3. 对比用户所述“不能用”与实际响应。

## Hypotheses & Verification
| ID | Hypothesis | Likelihood | Effort | Evidence |
|----|------------|------------|--------|----------|
| A | Flask 进程已停止 | Low | Low | REJECTED：PID 283492 python.exe app.py 正在运行 |
| B | 服务尚在建立索引，未监听端口 | Low | Low | REJECTED：127.0.0.1:5000 正在监听 |
| C | 5000 被其他程序占用或首页不可访问 | Low | Low | REJECTED：首页 HTTP 200，长度 5400 |
| D | 页面可打开但对话接口报错 | Medium | Low | REJECTED：/api/stats 与 /api/chat 均 HTTP 200，对话返回答案和检索结果 |

## Log Evidence
- Get-NetTCPConnection：127.0.0.1:5000 Listen，OwningProcess=283492。
- Invoke-WebRequest /：HTTP_STATUS=200，CONTENT_LENGTH=5400。
- Win32_Process：python.exe app.py，PID=283492。
- /api/stats：HTTP 200，77 个知识块，512 维向量。
- /api/chat：HTTP 200，正常返回飞天纹样回答与 3 条检索结果。

## Verification Conclusion
用户报告的故障未复现；首页、知识库和对话链路当前全部正常。无需业务代码修复。127.0.0.1 仅指向运行服务的这台电脑，其他设备不能用它访问本机服务。

## Final Evidence Gate
- **Evidence Sources**: Shell 命令 amhgriugkj、ssjhwcjnlx、kahhmqbodk、zjgesjlfmw。
- **progress_status**: verified
- **Hypothesis Conclusions**: A/B/C/D 均 REJECTED。
