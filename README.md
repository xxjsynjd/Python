# Python音频可视化工具集

在Android平板上用Termux+Python手搓的一套音频可视化工具。
不依赖GPU，不依赖X11，不用电脑，手机就能跑。  
输入一首歌，输出一整套可视化的MP4。

---

## 包含的工具

### 核心：音频转视频

| 脚本 | 功能 | 风格 |
|---|---|---|
| `Spectrum3DAudacious.py` | 3D频谱墙 | Audacious gl-spectrum风格；五种 PS 渐变（角度/线性/径向/对称/菱形）+ 底盘网格开关 + 纵深透明度渐变蒙版 + 贴图/文本对象与关键帧动画（线性/贝塞尔） |
| `Spectrum_2d.py` | 2D频谱竖条 | 经典FFT频谱 |
| `WMPVisualizer.py` | 瀑布图，也叫随机场景可视化 | Windows Media Player XP风格 |
| `VU_Meter.py` | 电平表 | 带回落+峰值保持+峰值dB数字图例（`--legend`/`--no-legend`） |
| `LoudMeter.py` | 响度计 | BS.1770 LUFS |
| `ThrustMeter.py` | 推力计 | 低频冲击感 |
| `VibrationMeter.py` | 震力计 | 低频震动波纹 |
| `NoiseGateMeter.py` | 噪声门 | 开关指示灯 |
| `SpeakerMeter.py` | 低音+高音喇叭 | 分频驱动双喇叭 |
| `ProgressBar.py` | 播放进度条 | 纯横条 |
| `TimelineRoll.py` | 滚动时间轴 | 波形+刻度线 |
| `PitchMeter.py` | 音符计 | YIN音高检测+滑音连音+BPM小节 |
| `PhaseMeter.py` | 立体声相位表 | 利萨茹矢量示波器，立体声相位与宽度分析 |
| `Oscilloscope.py` | 时域示波器 | 采样点轮廓折线；十六进制配色 / JSON 预设 / 峰谷值显示与线段（线性滑动·保持回落时长可调）/ 余晖拖尾边淡出边高斯模糊 |
| `StatusBarOverlay.py` | 显示状态栏，用于显示播放信息 | 作者/播放路径/已播/未播/总时长 |
| `TitleLineBar.py` | 显示标题栏，用于显示播放信息以及当前使用的工具的版本号 | 播放路径/歌曲名/歌手/专辑/专辑图片文件名/播放器名称与版本号/已播/未播/总时长 |

### AI 歌词逐字对齐

| 脚本 | 功能 |
|---|---|
| `LyricsDisplayAI.py` | 读取LRC，用Whisper逐字对齐，唱到哪弹哪；无歌词时画面等宽红字报错 `fatal: Unable to read ID3 tag: No Lyrics` |
| `GenerateAll.py` | 一首歌，一键跑全套 |

### PSD 图层与效果管理

| 脚本 | 功能 |
|---|---|
| `PSDEffectsManager.py` | PSD 图层与图层效果管理器：图层树 / 显隐 / 不透明度 / 混合模式可改；图层效果（投影、内阴影、外发光、内发光、描边、斜面和浮雕、颜色·渐变·图案叠加、光泽）可读、可开关、可调不透明度，改完写回 PSD。curses TUI + 无头 CLI（`--tree` / `--effects` / `--json` / `--md` / `--export`）；`--demo` 生成一份带效果的示例 PSD |

```bash
pip install psd-tools pillow

PSDEffectsManager.py 文件.psd                        # TUI：键盘改图层、f 进效果面板
PSDEffectsManager.py 文件.psd --effects              # 只看每层效果明细
PSDEffectsManager.py 文件.psd --fx-off "Red Circle=1" --out 副本.psd
PSDEffectsManager.py 文件.psd --export 输出目录       # 每层导出 PNG
PSDEffectsManager.py --demo 演示.psd                  # 造带投影/描边的示例
```

TUI：`↑↓` 移动 · `空格` 显隐 · `[ ]` 不透明度 · `b` 混合模式 · `n` 改名 · `f` 效果面板 · `x/X` 导出 · `w/W` 保存/另存 · `u` 撤销 · `/` 筛选 · `?` 帮助。  
边界：效果能读能改开关与透明度并回写，但不能新增/删除效果，也不做逐项渲染预览。

---

## 安装

### Termux(Android)

```bash
pkg install python ffmpeg
pip install numpy pillow soundfile
dpkg -i */*.deb # 或者：dpkg -i [要安装的包的文件名]
find . -name "*.whl" -exec pip install {} --force-reinstall --no-deps \;
```
注意运行过后，如果提示 `ModuleNotFoundError` ，请根据提示中说明的模块名称，安装模块依赖，并提交PR或者Issue到本仓库。  
```bash
cp -v Python/*.py $PREFIX/bin
```
附加：AI歌词对齐

```bash
pip install faster-whisper tokenizers huggingface-hub
```

注意：Termux上ctranslate2需要自己编译(源码里带pthread_setaffinity_np的坑，需要手动patch)。
不想折腾的话，LyricsDisplayAI.py会自动降级为整句均分模式。

附加：AI人声分离(Demucs)

```bash
pip install demucs
pip install --force-reinstall xet-core/hf_xet/target/wheels/hf_xet-1.7.0-cp314-cp314-android_24_arm64_v8a.whl
```

第一次跑会自动下载模型(约80MB)，缓存到.vocals_cache/，之后秒读。

---

用法  
单个工具

```bash
# 3D 频谱
Spectrum3DAudacious.py 歌.mp3 -o out.mp4

# 音符计（带 AI 人声分离）
PitchMeter.py 歌.mp3 -o out.mp4 --auto-vocals

# 歌词逐字弹跳
LyricsDisplayAI.py 歌.mp3 -o out.mp4 --auto-vocals --model base --lang zh
```

一键全套

```bash
GenerateAll.py 歌.mp3
```

输出到"歌_videos/"目录，17个仪表全在里面。  
只跑其中几个

```bash
GenerateAll.py 歌.mp3 --modes spectrum3d,pitch,lyrics
```

---

常用参数

| 参数 | 说明 | 默认 |
|---|---|---|
| --width / --height | 分辨率 | 1280x720 |
| --fps | 帧率 | 60 |
| --auto-vocals | 用Demucs分离人声 | 关 |
| --cache-dir | 人声缓存目录 | .vocals_cache |
| --model Whisper | 模型(AI歌词用) | base |
| --lang | 语言 | zh |
| --lrc | 手动指定LRC文件 | — |
| --font |中文字体路径 |自动查找 |
更多参数用--help查看。

---

3D频谱参数速查

```bash
Spectrum3DAudacious.py 歌.mp3 -o out.mp4 \
  --yaw-offset 180 \
  --osc-angle 40 \
  --hue-offset 0.375 \
  --flip-freq \
  --gradient angular \
  --grid \
  --pitch 35 \
  --width 720 --height 1280 --fps 30
```

渐变类型 `--gradient`：`angular` 角度扫掠(默认) / `linear` 线性 / `radial` 径向 / `reflected` 对称 / `diamond` 菱形；`--grid` 显示底盘网格线（默认关闭），格数跟随 `--bars`/`--rows`，线色跟随当前渐变类型/色相/翻转设置。  

频率标度 `--linear`（2D/3D 频谱通用）：默认对数分带（geomspace，低频密、高频疏，贴合人耳听觉）；指定后线性等分带（linspace，各频段等距，单个频率更直观）。幅度电平始终为 dB。
纵深透明度渐变蒙版（沿近→远方向，对标 PS 渐变编辑器上方不透明度色标），控制点成组重复：

| 参数 | 全称 | 含义 |
|---|---|---|
| `-p` | Point | 控制点序号 |
| `-a` | Alpha | 透明度 0~1（0=黑/全透，1=白/不透明） |
| `-l` | Location | 纵深位置 0~1（0=最近排，1=最远排） |
| `-c` | Center | 相邻两点渐变过渡中点 0~1（默认 0.5） |

`--preset-type` 内置预设：`none`(默认，不套用) / `white-to-black`(近端白实→远端黑透)；手动 `-p/-a/-l/-c` 优先于预设。示例：`-p 1 -a 1.0 -l 0.0 -c 0.5 -p 2 -a 0.15 -l 1.0 -c 0.5`（近端实、远端渐隐）。

#### 贴图 / 文本对象（选中式，可多对象）

```bash
--image-add cover=cover.png --select cover --image-x 0.3 --image-z 0.4 --image-scale 0.3 --obj-rot-z 10
--text-add title=频谱墙标题 --select title --text-size 32 --text-z 0.2 --text-align center --text-thickness 0.12
```

| 参数 | 作用 |
| --- | --- |
| `--image-add <id>=<路径>` | 注册图像对象（可重复多张）；`--select <id>` 选中后续属性作用对象 |
| `--image-x/y/z` | 对象 3D 位置；`--image-scale` 缩放；`--image-alpha` 透明度 0~1 |
| `--image-thickness` | 沿纵深挤出厚度 0~0.5；`--image-solid` 实体 3D 具象化；`--obj-rot-x/y/z` 对象旋转角（度） |
| `--text-add <id>=<文本>` | 注册文本对象；`--text-font/size/width/align` 字体/字号/框宽/对齐 |
| `--text-x/y/z` | 文本位置；`--text-rot-x/y/z` 旋转角；`--text-thickness` 立体厚度；`--text-clip` 被柱条遮挡(默认开)；`--text-float` 浮最前 |

#### 对象关键帧动画（多对象独立轨道，线性 / 贝塞尔混用）

```bash
--text-add title=开场标题
-ko title
  -kp 1 -kt 0    -k-y 0.35 -k-z 0.1  -k-rot-y 0
  -kp 2 -kt 1.5  -ktp bezier -kcb 0.25,0.1,0.25,1 -k-y 0.75 -k-rot-y 20
  -kp 3 -kt 3    -ktp linear -k-y 0.4  -k-rot-y -10
```

| 参数 | 作用 |
| --- | --- |
| `-ko <id>` | 切换当前动画轨道对象（须已注册） |
| `-kp <n>` | 新建关键帧点；`-kt <秒>` 当前帧时间（可小数） |
| `-ktp linear\|bezier` | 段间类型；`-kcb x1,y1,x2,y2` bezier cubic-bezier 四元组（缺省默认缓出） |
| `-k-x/y/z/scale/alpha/thickness/size/rot-x/rot-y/rot-z <值>` | 当前帧属性值（image 无 size，text 无 scale） |

> 完整参数与默认值见 Wiki「支持的可视化模式列表」。

---

依赖说明

| 依赖 | 用途 |
|---|---|
| numpy | FFT、RMS、YIN |
| Pillow | 逐帧绘制 |
| soundfile | 读音频 |
| ffmpeg | 解码音频+编码视频 |
| faster-whisper+ctranslate2 | AI歌词逐字对齐 |
| demucs | AI人声分离 |

---

已知坑  
· 内存：AI歌词对齐+4K渲染时会吃2GB左右内存，手机容易OOM(Out of Memory Killer，通常在低内存情况下出手，如果你的Termux正好在后台，那么你下一秒进Termux看到的一幕很有可能就是Termux启动画面，这个过程也叫冷启动，通常是进程被OOM Killer强制终止过后的点进去的一个画面，通常如果更恶劣的情况，会直接导致你的手机冷重启，直接导致你的手机冷重启的这玩意儿也叫内核恐慌。)  
· 硬盘：批量跑的时候注意空间，视频和缓存会迅速占满  
· ctranslate2：Termux仓库里的版本阉割了Whisper模型，需要自己从源码编译  
· 字体：不指定--font时脚本会自动找系统中文字体，找不到会显示方块  
那么如何判断Termux是否在你切换到后台的时候被杀掉了呢？其实有一点非常好判断：Termux在运行的过程当中会有一条常驻通知，长这样：

```text
>_ Termux
1 session

 [ Exit ] [ Acquire wakelock ]
```

如果你看到这条通知没了，那么就是被杀掉了，Android在退出应用的时候会顺带清理该应用的全部通知。  
安装插件(TWMPXPEM，Termux Windows Media Player XP Extension Manager)：

```bash
cp -v ./twmpxpem ./wmpvisualizer1 $PREFIX/bin
twmpxpem install [要安装的插件名字]
```

然后用新版的wmpvisualizer1重新跑一下可视化Windows Media Player视频渲染模块。  
此框架代码内置Audio Access and Rendering Framework。  
## 快速开始(懒人版)

1.安装Termux:

从F-Droid下载(推荐):
https://f-droid.org/packages/com.termux/

或从GitHub Releases:
https://github.com/termux/termux-app/releases

2.打开Termux,安装基础环境:

```bash
pkg update && pkg upgrade -y
pkg install python ffmpeg mpv -y
```

3.克隆本项目:

```bash
git clone https://github.com/xxjsynjd/Python
cd Python
```

4.安装hf_xet修复版(Termux+Python3.14必装):

```bash
pip install hf_xet-1.7.0-cp314-cp314-android_24_arm64_v8a.whl
```

5.试跑:

```bash
./LoudMeter.py 你的歌.flac -o 输出.mp4
```

---

许可证

MIT License

---

说明  
所有可视化都是离线逐帧渲染，不是录屏。  
同一个音频，可以输出电平表、频谱、瀑布、音符计、歌词等等十几种形态。  
这不是播放器，是一个把音频变成视频的工厂。

---

## 使用定位与发布建议

### 本项目到底做什么

本项目是一套**离线逐帧渲染的音频可视化引擎**：每一帧画面都由音频采样、FFT、RMS、YIN 等计算实时驱动，频谱柱、示波器折线、各类仪表指针都跟着声音信号变化。画面本身就是程序运行的 Demo 成果，而不是随便贴上去的一张静态背景。

### 不建议的用法：纯黑场/静态画面套壳

请不要把本仓库的渲染逻辑砍掉，只输出一帧不变的纯黑画面（或近乎无变化的静态图），把口述录音硬塞进 MP4，仅仅为了绕过平台"只能传视频、不能传音频"的限制。

- 这类成品画面没有任何有效信息，静音刷到的用户直接划走，停留和完播数据很差，容易被平台判定为低质 / 模板化内容而限流；
- 听众不方便开声音时，还得自己提取音轨再用 STT 转文字，等于把本该作者做好的文字工作甩给了观看者；
- 黑场套壳这件事本身跟本项目无关：剪映、PR 拖一条黑场视频轨对齐音频即可导出，FFmpeg 一行命令也能生成，不需要本仓库。

另外，也请不要把本项目输出的视频直接上传到不支持音频的平台。

### 推荐的发布搭配

口述录音+本项目渲染的可视化画面+正文文字提纲，三者各司其职：

- **文字**：放问题概括和3~5条核心要点，方便静音浏览、快速检索；
- **视频**：用本项目输出频谱/示波器/震力计/推力计/相位表等仪表画面，作为程序Demo展示；
- **音频**：承载完整的口述讲解和细节拓展。

不要正文只写"看视频"三个字就把内容全压在音轨里。

### 和剪辑软件的分工

- **PR/AE/PS**：擅长单条短视频的美术包装，叠贴纸、字幕动画、转场、自定义UI外壳；但音频渲染逻辑是封装好的预设，底层参数很难改，也不方便批量自动化。
- **本项目**：擅长批量自动化渲染、底层参数深度可调(渐变类型、色相翻转、相机俯仰角、纵深透明度蒙版等)，并且能在Termux/手机端离线跑。

两者可以配合：先用本项目跑出基础可视化画面，再导入PR叠上PS画好的播放器外壳做二次美化。

### 一句话边界

工具本身是中性的，关键看拿它做什么：是产出有独立展示价值的可视化作品，还是只做一层格式包装、把录音伪装成视频。请把本项目当**可视化渲染引擎**用，而不是当"音频转MP4转换器"用。  
电话：13956275846/19251335846  
V：xxjsynjd (信息技术疑难解答)  
Q：3550526842  
(下面均为粉丝最多的)  
\*\*\*音：信息技术疑难解答  
\*\*\*手：信息技术疑难解答  
\*\*\*站：信息技术疑难解答  
小\*\*\*书：信息技术疑难解答  
\*\*\*博：信息技术疑难解答  
\*\*\*度：信息技术疑难解答  
今\*\*\*条：信息技术疑难解答  
西\*\*\*视：信息技术疑难解答  
抖\*\*\*火山版：信息技术疑难解答   
虎牙直播(绝版)：信息技术疑难解答  
斗鱼：信息技术疑难解答  
微信视频号/公众号：信息技术疑难解答  
QQ频道号：疑难解答访问台、Termux交流社区  
作者：沈诗淳  
学校：江苏商贸职业学院-人工智能学院系部-计算机网络[2503]  
下面这些东西我告诉你们：不好用、病毒、盗版这些的，我直接死妈得了！(除非有的确实是没上传或者爆内存，诈骗电话勿扰。)  
记住了：我沈诗淳是个极其有爱心的人，有什么问题都可以随时来找我，凌晨一两点打爆我电话也都没关系。  
我是一个计算机爱好者，我比较喜欢去研究计算机软件底层的算法，并且将它用高级语言重新编写出来，比如说c sharp、C++、Python、Java、HTML，等等等等。但是我最喜欢的电脑软件。还得是VMware Workstation(因为那里可以玩Kali。)，听歌软件还得是Audacious，因为那个3D频谱太抽象了，它的gl-spectrum插件的设计是所有电竞玩家的喜爱。但是要说我最喜欢的Android终端跟Windows录屏软件，那就非Termux跟OBS Studio莫属了。  
除此之外，我还会Adobe Premiere Pro视频剪辑、Adobe Photoshop/GNU Image Manipulation Program修图、Adobe Audition/Audacity音频剪辑、Adobe Dreamweaver网页设计的CSS样式表设计、Adobe After Effects、Adobe Lightroom Classic、FL Studio...。  
那么今年2026年，我也是21岁了，那么在课余时间我都会选择听音乐来陶冶情操。那么同时我也是一个乐于助人的人，每次同学遇到事情，我都会第一个上前去帮忙。  
那么在抖音上教学也有差不多一年左右的时间了，总计所有平台加起来一共收获1000+个粉丝，目前的话呢也是收到了2000多的点赞，感谢咱们中国网友对我的支持！  
<p align="center">
  <img src="assests/01.jpg" width="45%">
  <img src="assests/02.jpg" width="45%">
</p>
<p align="center">
  <img src="assests/食堂.jpg" width="45%">
  <img src="assests/食堂02.jpg" width="45%">
</p>
<p align="center">
  <img src="assests/食堂03.jpg" width="45%">
  <img src="assests/食堂04.jpg" width="45%">
</p>

那么这两张照片呢是我一直去的那个食堂的附近。(这个是江苏商院的本部。)  
下面这些就是我们的教学楼：

<p align="center">
  <img src="assests/教学楼01.jpg" width="45%">
  <img src="assests/教学楼02.jpg" width="45%">
</p>

再下面就是我们的宿舍：(可能也不是)

<p align="center">
  <img src="assests/宿舍楼01.jpg" width="45%">
</p>

那么之前的话呢，我也是海门中专毕业的，那么目前为止在读大专。换句话说呢我是海门中专毕业的中专生。(海门市中等专业学校-信息-计算机应用[22CZ02])  
那我同学可能就要说了：这些功能不是播放器里面都有的吗？你在这儿做它干嘛呢？其实大家看一看下面这两张图就知道了：

<p align="center">
  <img src="assests/03.jpg" width="100%">
</p>
<p align="center">
  <img src="assests/04.jpg" width="100%">
</p>
<p align="center">
  <img src="assests/05.jpg" width="100%">
</p>
<p align="center">
  <img src="assests/06.jpg" width="100%">
</p>
<p align="center">
  <img src="assests/07.jpg" width="100%">
</p>
当现实无路可逃、绝望将希望缠绕的时候，大家可能想到的第一件事情就是放弃，但是我没有，我选择了"依旧无所谓地笑"——继续在这条路上干下去。但是有的同学要说了：手机不是都有录屏软件吗？直接录屏软件录下来不就得了吗？  
但是其实我不是这么想的，时间赶不上无所谓，重要的是态度。态度看的是什么？看的是你的创作质量，看的是你能不能留得住粉丝。所以就要有点高科技感的东西。但是手机的播放器有这种东西吗？没有。那要想让音乐有流动感怎么办？只有借助代码才是唯一解。  
人手动操作跟代码的效率，永远是代码在最前面。但是很多人看到代码就直接吓懵了：哇操了个的！这什么玩意儿？怎么全都是一堆英文字符？但是我没有，我选择了在这条路上"也不曾退后"，因为还有更多的粉丝等着我们的作品。但是，如果断更，那么面临的将是粉丝的取关。  
有一句话叫"人发明出来的东西，有的时候并不是自己想要发明，而是从绝境中被逼出来的。"，这跟我们的爱迪生是一样的，他的妈妈得了阑尾炎之后，家里的油灯实在是不方便，在他脑子里就有了一个念头：我是不是可以让这种东西以后变成通电就亮的东西？  
其实代码跟剪辑也是一样的，当你发现你电脑上的每一个组件都是靠画面渲染的时候，你就会发现：其实我用Python代码也可以做到这些。  
于是，就有了现在的这一套发明——音频可视化仪表自动生成器。

## 纪念

用这套工具为《天使的翅膀》生成的频谱可视化：  
https://github.com/user-attachments/assets/f84b497b-c3e1-4f08-9d81-465fba707602  
祝大家使用得愉快！喝水不忘挖井人，用这东西绝对不能忘了我沈诗淳！
