[CmdletBinding()]
param([string]$Preview = '')
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName PresentationFramework,PresentationCore,WindowsBase,System.Net.Http
$base = $PSScriptRoot
$mainFile = Join-Path $base 'basalt_config.json'

$liveFile = Join-Path $base 'basalt_tuning.json'
# The live-tuning contract (aggression range and default, knob ranges) is declared once in
# data/live_tuning.json; this copy is generated from it by tools/live_tuning_gen.py.
$spec = Get-Content -LiteralPath (Join-Path $base 'live_tuning.json') -Raw | ConvertFrom-Json
$utf8 = [Text.UTF8Encoding]::new($false)
$inv = [Globalization.CultureInfo]::InvariantCulture
[xml]$layout = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation" xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
 Title="Basalt  /  Qwen4 control panel" Width="1020" Height="740" MinWidth="860" MinHeight="610" WindowStartupLocation="CenterScreen" Background="#10151C" Foreground="#E8EDF2" FontFamily="Segoe UI" TextOptions.TextFormattingMode="Display">
 <Window.Resources>
  <Style TargetType="Button">
   <Setter Property="Background" Value="#273240"/><Setter Property="Foreground" Value="#ECF2F8"/><Setter Property="Padding" Value="15,9"/>
   <Setter Property="Margin" Value="4,0"/><Setter Property="FontSize" Value="13"/><Setter Property="FontWeight" Value="SemiBold"/><Setter Property="Cursor" Value="Hand"/>
   <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="Button"><Border CornerRadius="6" Background="{TemplateBinding Background}" Padding="{TemplateBinding Padding}"><ContentPresenter HorizontalAlignment="{TemplateBinding HorizontalContentAlignment}" VerticalAlignment="Center"/></Border>
   <ControlTemplate.Triggers><Trigger Property="IsMouseOver" Value="True"><Setter Property="Opacity" Value="0.75"/></Trigger><Trigger Property="IsEnabled" Value="False"><Setter Property="Opacity" Value=".4"/></Trigger></ControlTemplate.Triggers></ControlTemplate></Setter.Value></Setter>
  </Style>
  <Style TargetType="RadioButton">
   <Setter Property="Foreground" Value="#EAF0F5"/>
   <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="RadioButton">
    <Border Name="Chip" Background="#273240" CornerRadius="5" Padding="9,8" BorderThickness="1" BorderBrush="Transparent">
     <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
    </Border>
    <ControlTemplate.Triggers>
     <Trigger Property="IsChecked" Value="True">
      <Setter TargetName="Chip" Property="Background" Value="#67E5C2"/>
      <Setter Property="Foreground" Value="#082C29"/>
     </Trigger>
     <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Chip" Property="BorderBrush" Value="#84F2D2"/></Trigger>
     <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Chip" Property="BorderBrush" Value="#FFFFFF"/></Trigger>
    </ControlTemplate.Triggers>
   </ControlTemplate></Setter.Value></Setter>
  </Style>
  <Style TargetType="TextBox"><Setter Property="Background" Value="#111820"/><Setter Property="Foreground" Value="#F6F9FC"/><Setter Property="BorderBrush" Value="#405167"/><Setter Property="CaretBrush" Value="#5BE2C6"/><Setter Property="FontFamily" Value="Consolas"/><Setter Property="Padding" Value="10,8"/><Setter Property="FontSize" Value="15"/><Setter Property="VerticalContentAlignment" Value="Center"/></Style>
 </Window.Resources>
 <Grid Margin="26,22">
  <Grid.RowDefinitions><RowDefinition Height="Auto"/><RowDefinition Height="*"/><RowDefinition Height="Auto"/></Grid.RowDefinitions>
  <DockPanel Margin="2,0,0,22">
   <StackPanel Orientation="Horizontal" DockPanel.Dock="Right" VerticalAlignment="Center">
    <Button Name="Start" Content="Start"/><Button Name="Stop" Foreground="#FFB393" Content="Stop"/><Button Name="Restart" Content="Restart"/>
   </StackPanel>
   <StackPanel><StackPanel Orientation="Horizontal"><Path Data="M0,19 L8,2 L15,19 Z M12,2 L21,2 L28,19 L20,19 Z" Fill="#69E3C1" VerticalAlignment="Center"/><TextBlock Text="Basalt" FontSize="25" FontWeight="Bold" Margin="12,0,16,0"/><TextBlock Name="Status" Text="Checking server..." Foreground="#6DE5C4" VerticalAlignment="Center" FontSize="14"/></StackPanel>
    <TextBlock Name="Model" Text="Qwen4" Foreground="#9AABBD" FontSize="13" Margin="0,5,0,0"/>
   </StackPanel>
  </DockPanel>
  <Grid Grid.Row="1"><Grid.ColumnDefinitions><ColumnDefinition Width="185"/><ColumnDefinition Width="*"/></Grid.ColumnDefinitions>
   <DockPanel Margin="0,0,20,0">
    <StackPanel DockPanel.Dock="Bottom">
     <TextBlock Text="LOCAL FILES" FontSize="11" FontWeight="Bold" Foreground="#93ABC2" Margin="6,0,0,10"/>
     <Button Name="Folder" Content="Open folder" Margin="0,0,0,7"/>
     <Button Name="Refresh" Content="Reload settings" Margin="0,0,0,7"/>
     <Button Name="Restore" Content="Undo last save" Margin="0,0,0,0"/>
    </StackPanel>
    <StackPanel Name="Nav"/>
   </DockPanel>
   <Border Grid.Column="1" Background="#19212C" CornerRadius="12" Padding="24,20">
    <Grid><Grid.RowDefinitions><RowDefinition Height="Auto"/><RowDefinition Height="*"/><RowDefinition Height="Auto"/></Grid.RowDefinitions>
     <StackPanel><TextBlock Name="Heading" FontSize="22" FontWeight="SemiBold"/><TextBlock Name="Sub" FontSize="13" TextWrapping="Wrap" Foreground="#B2C1D0" Margin="0,6,0,12"/></StackPanel>
     <ScrollViewer Name="Scroller" Grid.Row="1" VerticalScrollBarVisibility="Auto"><Grid Name="Body"/></ScrollViewer>
     <DockPanel Grid.Row="2" Margin="0,16,0,0">
      <Button Name="Save" Content="Apply live" DockPanel.Dock="Right" Background="#67E5C2" Foreground="#082C29" Padding="22,11"/>
      <TextBlock Name="Hint" Foreground="#AEC2D9" TextWrapping="Wrap" VerticalAlignment="Center" FontSize="12" Margin="0,0,14,0"/>
     </DockPanel>
    </Grid>
   </Border>
  </Grid>
  <TextBlock Name="Message" Grid.Row="2" FontSize="13" Margin="3,16,3,0" Foreground="#9FADBF" TextWrapping="Wrap" Text="Settings are checked before saving. The server stays local to this PC."/>
 </Grid>
</Window>
'@
$window = [Windows.Markup.XamlReader]::Load([Xml.XmlNodeReader]::new($layout))
function Find-Control($name) { $window.FindName($name) }
function Set-Note($message, $color='#9FADBF') {
    (Find-Control Message).Text = $message
    (Find-Control Message).Foreground = $color
}
$pages = @(
 @('Live tuning','Live tuning','Change limits without reloading Qwen4. Auto is available for window size, workers and CPU share.','New admissions respect the running and context limits. Work in progress keeps its budget.'),
 @('Model','Model and capacity','Allocate enough capacity when loading the model. Live limits cannot exceed these settings.','DFlash2 uses the existing checkpoint. Raising capacity may require more GPU or system memory.'),
 @('Memory & CPU','Memory and CPU','The KV cap is shared by all slots. Weights, experts and scratch buffers are separate.','Auto worker count and CPU share use these values as the ceiling and starting point respectively.'),
 @('Routing','Expert routing','Optional speed experiments. Both settings change which experts contribute to the answer.','Keep both off for the original routing. Try one change at a time and check actual code quality.'),
 @('Performance','Performance experiments','Startup settings for Qwen4. Try one change at a time with the same workload.','Save startup, then restart when your requests finish. Check mode adds overhead.'),
 @('Server','Local server','Connection, vision and response settings. Changing the port also requires updating clients.','The endpoint stays on this computer. Output fitting can shorten a response when room is tight.')
)
$boxes=@{}
$rules=@{}
$panels=@()
$buttons=@()
function Show-Section([int]$i) {
    $script:tab=$i
    (Find-Control Scroller).ScrollToTop()
    for($j=0;$j -lt $pages.Count;$j++){
        $panels[$j].Visibility = if($i -eq $j){'Visible'}else{'Collapsed'}
        $buttons[$j].Background = if($i -eq $j){'#20423F'}else{'#10151C'}
        $buttons[$j].Foreground = if($i -eq $j){'#84F2D2'}else{'#BCC9D6'}
    }
    (Find-Control Heading).Text=$pages[$i][1]
    (Find-Control Sub).Text=$pages[$i][2]
    (Find-Control Hint).Text=$pages[$i][3]
    (Find-Control Save).Content=if($i -eq 0){'Apply live'}else{'Save startup'}
}
for($i=0;$i -lt $pages.Count;$i++){
    $button=[Windows.Controls.Button]::new()
    $button.Content=$pages[$i][0]
    $button.HorizontalContentAlignment='Left'
    $button.Tag=$i
    $button.Margin='0,0,0,5'
    $button.Padding='13,12'
    $button.Add_Click({Show-Section $this.Tag})
    [void](Find-Control Nav).Children.Add($button)
    $buttons+=$button
    $panel=[Windows.Controls.StackPanel]::new()
    [void](Find-Control Body).Children.Add($panel)
    $panels+=$panel
}
function Add-Setting($section,$key,$title,$desc,$kind,$lo=0,$hi=1,$quick=''){
    $rules[$key]=@($section,$title,$kind,$lo,$hi)
    $row=[Windows.Controls.DockPanel]::new()
    $row.Margin=if($kind -eq 'choice'){'0,14,7,14'}else{'0,9,7,9'}
    if($kind -eq 'choice'){
        $inputBox=[Windows.Controls.StackPanel]::new()
        $inputBox.Orientation='Horizontal'
        foreach($choice in $lo.Split('|')){
            $option=[Windows.Controls.RadioButton]::new()
            $option.Content=$choice
            $option.GroupName=$key
            $option.FontWeight='SemiBold'
            $option.MinWidth=54
            $option.FontSize=13
            $option.Margin='0,2,5,2'
            $option.Cursor='Hand'
            $option.ToolTip="$title - $choice"
            [void]$inputBox.Children.Add($option)
        }
    }else{
        $inputBox=[Windows.Controls.TextBox]::new()
        $inputBox.HorizontalScrollBarVisibility='Hidden'
    }
    $inputBox.ToolTip=$key
    $inputBox.Width=if($kind -eq 'choice'){194}elseif($kind -eq 'file'){270}elseif($section -eq 0){105}else{180}
    $inputBox.VerticalAlignment='Center'
    $inputBox.HorizontalAlignment='Right'
    $boxes[$key]=$inputBox
    if($quick){
        $action=[Windows.Controls.Button]::new()
        $action.Tag=@($inputBox,$quick)
        $action.Content=$quick
        $action.Width=74
        $action.Margin='8,0,0,0'
        $action.VerticalAlignment='Center'
        $action.Add_Click({$this.Tag[0].Text=$this.Tag[1]})
        [Windows.Controls.DockPanel]::SetDock($action,'Right')
        [void]$row.Children.Add($action)
    }
    [Windows.Controls.DockPanel]::SetDock($inputBox,'Right')
    [void]$row.Children.Add($inputBox)
    $label=[Windows.Controls.StackPanel]::new()
    $label.VerticalAlignment='Center'
    $label.Margin='0,0,12,0'
    $a=[Windows.Controls.TextBlock]::new()
    $a.Text=$title
    $a.FontSize=14
    $a.FontWeight='SemiBold'
    $a.Foreground='#EAF0F5'
    $b=[Windows.Controls.TextBlock]::new()
    $b.Text=$desc
    $b.FontSize=12
    $b.TextWrapping='Wrap'
    $b.Margin='0,3,0,0'
    $b.Foreground='#A7BBD0'
    [void]$label.Children.Add($a)
    [void]$label.Children.Add($b)
    [void]$row.Children.Add($label)
    [void]$panels[$section].Children.Add($row)
}
Add-Setting 0 'live.spec' 'Verification window' '1 to 8 rows including the anchor. Auto follows draft acceptance per slot.' 'aint' 1 8 auto
Add-Setting 0 'live.draft-aggressiveness' 'Draft aggressiveness' '0 to 100. 50 keeps the original policy. Higher values try more draft rows within the window. Try 65, then compare elapsed time.' 'int' $spec.draft_aggressiveness.min $spec.draft_aggressiveness.max ([string]$spec.draft_aggressiveness.default)
Add-Setting 0 'live.pool-workers' 'Expert workers' 'Auto learns separate worker counts for 1, 2-3 and 4+ active slots.' 'aint' 1 128 auto
Add-Setting 0 'live.prefill-cpu-share' 'Prefill CPU share' 'Auto balances CPU and GPU time and adjusts prompt chunks during shared decode. A fixed share is 0 to 1.' 'afloat' 0 1 auto
Add-Setting 0 'live.max-running' 'Concurrent requests' 'Queue extra requests. All slots remain available for prefix reuse.' 'int' 1 256
Add-Setting 0 'live.max-context' 'Context per request' 'Total tokens for input and output. Minimum 128.' 'int' 128 1048576
$knobDefaults=@{'moe-cfg'=0;'hc-2cta'=2;'mid-db'=2;'spec-dynamic-width'=0;'prompt-spread'=0;'decode-bus-percent'=0;'expert-predict'=1;'adapt-decay'=0.85;'adapt-every'=1;'adapt-swaps'=96;'decode-cpu-share'=0;'cum-scale'=1;'prompt-floor-rows'=1024;'floor-bind'=0;'expert-profile-save-every'=10}
Add-Setting 0 'live.moe-cfg' 'MoE tile shape' '0 keeps the default tile shapes. 1-5 pick the 5060 Ti-tuned gate/up and down shapes. Takes effect at the next kernel launch.' 'int' $spec.knobs.'moe-cfg'.min $spec.knobs.'moe-cfg'.max $knobDefaults['moe-cfg']
Add-Setting 0 'live.hc-2cta' 'Head-compute CTA mode' '0, 1 or 2: the two-CTA head-compute mode. Takes effect at the next kernel launch.' 'int' $spec.knobs.'hc-2cta'.min $spec.knobs.'hc-2cta'.max $knobDefaults['hc-2cta']
Add-Setting 0 'live.mid-db' 'Mid-chain double buffer' 'Bit 1 double-buffers the 2048-wide int8-row output halves. Takes effect at the next kernel launch.' 'int' $spec.knobs.'mid-db'.min $spec.knobs.'mid-db'.max $knobDefaults['mid-db']
Add-Setting 0 'live.spec-dynamic-width' 'Adaptive batch drafting' '0 off, 1 on. At 50% acceptance or higher, try wider drafts within the verification and context limits.' 'int' 0 1 0
Add-Setting 0 'live.prompt-spread' 'Extra text checkpoints' '0 off, 1 on. Save recent turn boundaries for edits. Needs prompt caching and may add prefill time.' 'int' 0 1 0
Add-Setting 0 'live.expert-predict' 'Next-layer expert prefetch' '0 off, 1 on. Idle workers predict one CPU expert between batch layers. Uses CPU cache or file read-ahead. No extra VRAM.' 'int' 0 1 1
Add-Setting 0 'live.decode-bus-percent' 'Decode GPU miss share (%)' '0 automatic. 1 to 100 targets that share of eligible misses over PCIe during decode. Staging and placement limits apply.' 'int' 0 100 0
Add-Setting 0 'live.adapt-decay' 'Adaptive tier decay' '0 to 1. The routing counts are multiplied by this after each adaptive round; lower follows topic changes sooner.' 'float' $spec.knobs.'adapt-decay'.min $spec.knobs.'adapt-decay'.max $knobDefaults['adapt-decay']
Add-Setting 0 'live.adapt-every' 'Adaptive round cadence' 'One adaptive round every N decode windows. 1 rounds every window.' 'int' $spec.knobs.'adapt-every'.min $spec.knobs.'adapt-every'.max $knobDefaults['adapt-every']
Add-Setting 0 'live.adapt-swaps' 'Adaptive swaps per round' 'Up to N experts swapped in per round. Clamped to the startup --adapt-swaps: the RAM spare arena is sized for it.' 'int' $spec.knobs.'adapt-swaps'.min $spec.knobs.'adapt-swaps'.max $knobDefaults['adapt-swaps']
Add-Setting 0 'live.decode-cpu-share' 'Decode CPU share' '0 automatic. 0 to 1 fixes that share of eligible decode misses on the CPU side instead of the bus.' 'float' $spec.knobs.'decode-cpu-share'.min $spec.knobs.'decode-cpu-share'.max $knobDefaults['decode-cpu-share']
Add-Setting 0 'live.cum-scale' 'Draft cumulative scale' 'Scales the draft cumulative confidence. 1 keeps the default.' 'float' $spec.knobs.'cum-scale'.min $spec.knobs.'cum-scale'.max $knobDefaults['cum-scale']
Add-Setting 0 'live.prompt-floor-rows' 'Prompt floor rows' 'The adaptive prompt budget floor in rows, 1 to 8192.' 'int' $spec.knobs.'prompt-floor-rows'.min $spec.knobs.'prompt-floor-rows'.max $knobDefaults['prompt-floor-rows']
Add-Setting 0 'live.floor-bind' 'Prompt floor binds' '0 off, 1 on. Let the floor bind below 1024 rows.' 'int' 0 1 $knobDefaults['floor-bind']
Add-Setting 0 'live.expert-profile-save' 'Profile save path' 'Where the learned expert placement is saved between requests and at exit. Empty leaves the startup --expert-profile-save in charge.' 'path' 1 512
Add-Setting 0 'live.expert-profile-save-every' 'Profile save interval' 'Minimum minutes between periodic saves. 0 saves on exit only.' 'float' $spec.knobs.'expert-profile-save-every'.min $spec.knobs.'expert-profile-save-every'.max $knobDefaults['expert-profile-save-every']
Add-Setting 1 'model.model' 'Local checkpoint' 'Existing .basalt file. No downloads.' 'file'
Add-Setting 1 'model.alias' 'API model ID' 'Match the ID used in OpenCode.' 'text'
Add-Setting 1 'model.drafter' 'Draft method' 'dflash2 or mtp. Live draft, worker and CPU share controls require dflash2.' 'enum' 'dflash2|mtp'
Add-Setting 1 'model.spec' 'Startup window' '2 to 8 rows. Basalt may add two lookup rows up to eight.' 'int' 2 8
Add-Setting 1 'model.max-running' 'Allocated slots' '1 to 10 on this profile. More slots use more memory.' 'int' 1 10
Add-Setting 1 'model.max-context' 'Allocated context' '128 to 1,048,576 tokens per slot.' 'int' 128 1048576
Add-Setting 1 'model.gpu' 'GPU index' '0 selects the RTX 5060 Ti.' 'gpu' 0 0
Add-Setting 2 'engine.pool-workers' 'Worker ceiling' '1 to 16 workers plus the host thread.' 'int' 1 16
Add-Setting 2 'engine.prefill' 'Prompt chunk' 'auto or an integer token count. Auto fits available memory.' 'aint' 1 65536
Add-Setting 2 'engine.prefill-cpu-share' 'Initial CPU share' '0 to 1. Set the live field to a number to lock it.' 'float' 0 1
Add-Setting 2 'model.kv' 'KV format' 'nvfp4, int8 or q4_0. Changing precision may affect quality.' 'enum' 'nvfp4|int8|q4_0'
Add-Setting 2 'engine.kv-vram-mib' 'KV GPU ceiling (MiB)' 'Elastic KV can use RAM above this shared GPU budget.' 'int' 1 16384
Add-Setting 2 'engine.kv-resident' 'Resident KV tokens' 'Keep 0 with the shared KV ceiling.' 'int' 0 1048576
Add-Setting 2 'engine.vram-reserve-mib' 'VRAM reserve (MiB)' 'Planning headroom for Windows and other apps.' 'int' 0 16384
Add-Setting 2 'engine.ram-reserve-mib' 'RAM reserve (MiB)' 'Leave system memory for other workloads.' 'int' 0 131072
Add-Setting 2 'engine.resident-experts' 'RAM expert cache' 'true or false. Retain CPU copies where supported.' 'bool'
Add-Setting 2 'engine.ple-io' 'PLE storage' 'ram or direct for per-layer embeddings.' 'enum' 'ram|direct'
Add-Setting 3 'engine.route-tail-skip' 'Skip low-ranked misses' 'Off or 1 to 7. Try 7 first. Lower values can drop more expert contributions.' 'offint' 1 7 off
Add-Setting 3 'engine.route-prior' 'Favor GPU-resident experts' 'Off or above 0 through 16. Start at 0.05. High values can strongly distort routing.' 'offfloat' 0 16 off
Add-Setting 5 'server.host' 'Host' 'Loopback only for this local control panel.' 'enum' '127.0.0.1|localhost'
Add-Setting 5 'server.port' 'Port' '8081 is the current OpenCode endpoint.' 'int' 1024 65535
Add-Setting 5 'model.fit-max-tokens' 'Fit requested output' 'true or false. Shorten the output budget if needed.' 'bool'
Add-Setting 5 'model.vision' 'Vision' 'dynamic, cpu or off. Dynamic loads when needed.' 'vision' 'dynamic|cpu|off'

Add-Setting 4 'draft_cost' 'Cost-aware drafting' 'Adjust how many draft tokens to verify based on the cost across active slots.' 'choice' 'Off|On' 1
Add-Setting 4 'expert_cost' 'Cost-weighted expert caching' 'Give costly CPU layers more cache priority when expert slots are interchangeable.' 'choice' 'Off|On' 0
Add-Setting 4 'gdn_fold' 'Deferred GDN updates' 'Apply pending state during the next window. Check compares state for debugging.' 'choice' 'Off|On|Check' 0
Add-Setting 4 'direct_nvfp4' 'Direct NVFP4 attention' 'Requires NVFP4 KV on Qwen4. Results may differ slightly from standard attention.' 'choice' 'Off|On' 0
Add-Setting 4 'kv_prefetch' 'KV prefetch' 'Fetch the next value tile early. Requires Direct NVFP4 attention and nvfp4 KV.' 'choice' 'Off|On' 0
Add-Setting 4 'kv_locality' 'KV batch locality' 'Group similar history lengths across adjacent decode batches. No effect with a single batch.' 'choice' 'Off|On' 0
Add-Setting 4 'graph_prio_low' 'Low priority for secondary graphs' 'Restart required. Give competing streams priority.' 'choice' 'Off|On' 1
Add-Setting 4 'numa_place' 'NUMA worker placement' 'Restart required. Intended for multiple memory nodes.' 'choice' 'Off|On' 0
Add-Setting 4 'tokenizer_parallel' 'Parallel native tokenizer' 'Restart required. Large native inputs can use eight vocabulary copies. Python tokenization is separate.' 'choice' 'Off|On' 0
Add-Setting 4 'attn_f16qk' 'FP16 attention tile scores' 'Restart required. Changes precision on supported attention paths. Compare output quality.' 'choice' 'Off|On' 0
Add-Setting 4 'coprune' 'Protect shared experts' 'Restart required. Requires Skip low-ranked misses under Routing. Rescales surviving weights and changes outputs.' 'choice' 'Off|On' 0
Add-Setting 4 'spec_coupled' 'Coupled sampling' 'Restart required. The coupled accept resamples the exact residual. Compare output quality.' 'choice' 'Off|On' 1
Add-Setting 4 'expert_evict' 'Hot expert eviction' 'Restart required. Evict cold experts by hotness when expert slots are tight.' 'choice' 'Off|On' 1
Add-Setting 4 'park_kv_int8' 'INT8 KV parking' 'Restart required. Park KV as INT8 to save VRAM.' 'choice' 'Off|On' 1
Add-Setting 4 'kv_offload' 'KV offload' 'Restart required. Stream KV over PCIe to free VRAM.' 'choice' 'Off|On' 1
Add-Setting 4 'dec_bs' 'Block-scaled decode' 'Restart required. Experimental E4M3 block-scaled GPU expert tiles. Output can change.' 'choice' 'Off|On' 0
Add-Setting 4 'engine.kv-block-share' 'KV block share' 'Restart required. Reuse exact-position prefix KV blocks across sessions.' 'choice' 'Off|On' 1
Add-Setting 4 'graph_prio_raise' 'Raise GDN/QSA graph priority' 'Restart required. Post-capture, run GDN/QSA nodes at greatest priority. Off until an ABBA confirms the win.' 'choice' 'Off|On' 1
$notice=[Windows.Controls.TextBlock]::new()
$notice.Text=@"
Now available (validated by targeted checks)
INT8 parking, KV offload, hot eviction, coupled sampling and shared KV pages passed their
replacement checks and are on by default. Block-scaled decode is optional and approximate.
Check the engine log for dec_bs dispatch. Restart required for all of these.
"@
$notice.TextWrapping='Wrap'
$notice.Foreground='#F7C47C'
$notice.Margin='0,16,8,16'
[void]$panels[4].Children.Add($notice)
$experiments=@('draft_cost','expert_cost','gdn_fold','direct_nvfp4','kv_prefetch','kv_locality','graph_prio_low','numa_place','tokenizer_parallel','attn_f16qk','coprune','spec_coupled','expert_evict','park_kv_int8','kv_offload','dec_bs','graph_prio_raise')
function Read-Experiments($cfg) {
    if($null -ne $cfg.models[0].exp){throw 'Move model.exp into engine.exp before editing this single-model profile.'}
    $values=@{}
    foreach($k in $experiments){$values[$k]=$rules[$k][4]}
    foreach($part in ([string]$cfg.engine.exp).Split(',')){
        $k,$v=$part -split '=',2
        if($k -in $experiments){
            if($v -notmatch '^[0-2]$' -or [int]$v -ge $boxes[$k].Children.Count){throw "Invalid value for $k."}
            $values[$k]=[int]$v
        }
    }
    foreach($k in $experiments){$boxes[$k].Children[$values[$k]].IsChecked=$true}
}
function Save-Experiments($cfg) {
    $parts=@(([string]$cfg.engine.exp).Split(',') | Where-Object {$_ -and ($_ -split '=',2)[0] -notin $experiments})
    foreach($k in $experiments){
        $value=Read-Field $k
        if($k -eq 'direct_nvfp4' -and $value -and $cfg.models[0].kv -ne 'nvfp4'){
            throw 'Choose nvfp4 on Memory & CPU or switch off Direct NVFP4 attention.'
        }
        if($k -eq 'kv_prefetch' -and $value -and !(Read-Field direct_nvfp4)){
            throw 'Turn on Direct NVFP4 attention or switch off KV prefetch.'
        }
        if($k -eq 'coprune' -and $value -and !$cfg.engine.'route-tail-skip'){throw 'Enable Skip low-ranked misses before Protect shared experts.'}
        if(!$value -and $k -in @('graph_prio_low','numa_place','tokenizer_parallel','attn_f16qk','coprune')){continue}
        $parts+="$k=$value"
    }
    $cfg.engine | Add-Member -Force -NotePropertyName exp -NotePropertyValue ($parts -join ',')
}
function Read-Field($key) {
    $section,$title,$kind,$lo,$hi=$rules[$key]
    if($kind -eq 'choice'){
        foreach($option in $boxes[$key].Children){
            if($option.IsChecked){
                $i=$boxes[$key].Children.IndexOf($option)
                if($key -in $experiments){return $i}
                return [bool]$i
            }
        }
        throw "Choose a value for $title."
    }
    $v=$boxes[$key].Text.Trim()
    if($kind -in 'aint','afloat' -and $v -eq 'auto'){return 'auto'}
    if($kind -in 'offint','offfloat' -and $v -in 'off','false'){return $false}
    if($kind -eq 'bool'){
        if($v -notin 'true','false'){throw "$title requires true or false."}
        return $v -eq 'true'
    }
    if($kind -eq 'file'){
        if(!(Test-Path -LiteralPath $v -PathType Leaf) -or !$v.EndsWith('.basalt')){throw "Choose an existing local .basalt checkpoint."}
        return $v
    }
    if($kind -eq 'text'){
        if(!$v -or $v -match '\s'){throw "Use a model ID without spaces."}
        return $v
    }
    if($kind -eq 'path'){
        if(!$v){return $null}
        if($v.Length -gt $hi){throw "$title must be at most $hi characters."}
        return $v
    }
    if($kind -in 'enum','vision'){
        if($v -notin $lo.Split('|')){throw "Choose $title from $lo"}
        return $v.ToLowerInvariant()
    }
    if($kind -like '*float'){
        if($v -notmatch '^(?:\d+(?:\.\d+)?|\.\d+)$'){throw "$title needs a decimal number."}
        $n=[double]::Parse($v,$inv)
        if($kind -eq 'offfloat' -and $n -le 0){throw "Use off or a positive routing bias."}
    } else {
        if($v -notmatch '^\d+$'){throw "$title needs a whole number."}
        $n=[int]::Parse($v,$inv)
    }
    if($n -lt $lo -or $n -gt $hi){throw "$title must be between $lo and $hi."}
    if($kind -eq 'gpu'){return [string]$n}
    return $n
}
function Read-LiveSettings {
    $settings=$rawLive|ConvertFrom-Json
    if($null -eq $settings.PSObject.Properties['draft-aggressiveness']){
        $settings|Add-Member -NotePropertyName 'draft-aggressiveness' -NotePropertyValue $spec.draft_aggressiveness.default
    }
    foreach($k in $knobDefaults.Keys){
        if($null -eq $settings.PSObject.Properties[$k]){
            $settings|Add-Member -NotePropertyName $k -NotePropertyValue $knobDefaults[$k]
        }
    }
    return $settings
}
function Read-Panel {
    $script:rawMain=[IO.File]::ReadAllText($mainFile)
    $script:rawLive=[IO.File]::ReadAllText($liveFile)
    $cfg=$rawMain|ConvertFrom-Json
    $limits=Read-LiveSettings
    if($cfg.models.Count -ne 1 -or $cfg.version -ne 2){ throw 'This panel needs a single Qwen4 profile in version 2 format.' }
    $rows=@{live=$limits;engine=$cfg.engine;model=$cfg.models[0];server=$cfg.server}
    foreach($key in $rules.Keys) {
        if($key -in $experiments){continue}
        $group,$name=$key.Split('.')
        $v=$rows[$group].$name
        if($rules[$key][2] -eq 'choice'){
            if($v){$boxes[$key].Children[1].IsChecked=$true}else{$boxes[$key].Children[0].IsChecked=$true}
            continue
        }
        if($rules[$key][2] -like 'off*' -and !$v){$v='off'}
        if($v -is [bool]){$v=$v.ToString().ToLowerInvariant()}
        $boxes[$key].Text=[Convert]::ToString($v,$inv)
        $boxes[$key].CaretIndex=$boxes[$key].Text.Length
    }
    Read-Experiments $cfg
    $script:port=[int]$cfg.server.port
    (Find-Control Model).Text="$($cfg.models[0].alias)    /    $($cfg.models[0].drafter)    /    localhost:$port"
    $boxes['engine.kv-resident'].IsReadOnly=$true
    $boxes['model.gpu'].IsReadOnly=$true
}
function Test-Limits($limits,$cfg) {
    $m=$cfg.models[0]
    if($limits.'max-running' -gt $m.'max-running' -or $limits.'max-context' -gt $m.'max-context'){throw "Live limits must fit $($m.'max-running') slots and $($m.'max-context') tokens. Lower the live values first or raise startup capacity and restart."}
    if($limits.'pool-workers' -ne 'auto' -and [int]$limits.'pool-workers' -gt $cfg.engine.'pool-workers'){throw 'Live workers exceed the pool ceiling.'}
    if($limits.spec -ne 'auto' -and [int]$limits.spec -gt $m.spec){throw 'Live window exceeds the saved window. Increase it on the Model page first.'}
    if($cfg.engine.'kv-resident' -ne 0){throw 'Shared KV requires kv-resident 0.'}
    if($cfg.engine.'live-tuning-file'.Replace('/','\') -ne $liveFile){throw 'The live tuning file path changed outside this panel.'}
}
function Get-Changes([bool]$isLive) {
    $cfg=$rawMain|ConvertFrom-Json
    $limits=Read-LiveSettings
    $rows=@{live=$limits;engine=$cfg.engine;model=$cfg.models[0];server=$cfg.server}
    foreach($key in $rules.Keys) {
        if($key -in $experiments){continue}
        $group,$name=$key.Split('.')
        if(($group -eq 'live') -ne $isLive){continue}
        $rows[$group].$name=Read-Field $key
    }
    Test-Limits $limits $cfg
    if($isLive){
        # A knob the file never carried and the panel left at its default stays out, so the --exp gate keeps charge.
        $orig=$rawLive|ConvertFrom-Json
        foreach($k in $knobDefaults.Keys){
            $d=$knobDefaults[$k]
            if($null -eq $orig.PSObject.Properties[$k] -and $limits.$k -eq $d){ $limits.PSObject.Properties.Remove($k) }
        }
        foreach($p in @($limits.PSObject.Properties)){ if($null -eq $p.Value){ $limits.PSObject.Properties.Remove($p.Name) } }
        return ($limits|ConvertTo-Json -Depth 12)
    }
    Save-Experiments $cfg
    return ($cfg|ConvertTo-Json -Depth 30)
}
function Write-PanelFile($path,$content) {
    if([IO.File]::ReadAllText($mainFile) -cne $rawMain -or [IO.File]::ReadAllText($liveFile) -cne $rawLive){throw 'A file changed outside this panel. Reload settings before saving.'}
    $tmp="$path.$([guid]::NewGuid()).tmp"
    [void]($content|ConvertFrom-Json)
    [IO.File]::WriteAllText($tmp,$content+[Environment]::NewLine,$utf8)
    [IO.File]::Replace($tmp,$path,"$path.previous")
}
(Find-Control Save).Add_Click({
    try {
        $isLive=($tab -eq 0)
        $content=Get-Changes $isLive
        if($isLive){
            Write-PanelFile $liveFile $content
            $script:rawLive=[IO.File]::ReadAllText($liveFile)
            Set-Note 'Live settings saved. The engine checks at the next request or decode boundary.' '#6DE5C4'
        }else{
            Write-PanelFile $mainFile $content
            $script:rawMain=[IO.File]::ReadAllText($mainFile)
            $script:port=($rawMain|ConvertFrom-Json).server.port
            Set-Note 'Startup pages saved. Restart to load the changes. Live controls have a separate Apply button.' '#F7CA84'
        }
    } catch {Set-Note $_.Exception.Message '#FFB393'}
})
(Find-Control Refresh).Add_Click({try {Read-Panel; Set-Note 'Reloaded both files from disk.'}catch{Set-Note $_.Exception.Message '#FFB393'}})
(Find-Control Folder).Add_Click({Invoke-Item -LiteralPath $base})
(Find-Control Restore).Add_Click({
    try{
        $path=if($tab -eq 0){$liveFile}else{$mainFile}
        if(!(Test-Path -LiteralPath "$path.previous")){throw 'There is no previous save for this file yet.'}
        $old=[IO.File]::ReadAllText("$path.previous")
        if($tab -eq 0){Test-Limits ($old|ConvertFrom-Json) ($rawMain|ConvertFrom-Json)}
        else{Test-Limits ($rawLive|ConvertFrom-Json) ($old|ConvertFrom-Json)}
        if([Windows.MessageBox]::Show($window,"Restore the previous copy of $path and discard unsaved edits?","Restore settings","YesNo","Question") -eq 'Yes'){
            Write-PanelFile $path $old
            Read-Panel
            Set-Note 'Previous copy restored. Restart for startup changes.'
        }
    }catch{Set-Note $_.Exception.Message '#FFB393'}
})
function Invoke-ServerAction($action) {
    if($action -ne 'Start' -and [Windows.MessageBox]::Show($window,"$action this server? Active requests will end. Only saved settings are used.","Basalt","YesNo","Warning") -ne 'Yes'){return}
    $proc=Start-Process -FilePath (Join-Path $base "$action-Basalt.bat") -WorkingDirectory $base -PassThru
    Set-Note "$action requested. The server console shows progress and any errors."
}
foreach($op in 'Start','Stop','Restart'){(Find-Control $op).Add_Click({try{Invoke-ServerAction $this.Name}catch{Set-Note $_.Exception.Message '#FFB393'}})}
Read-Panel
Show-Section 0
if($Preview){
    [void](Get-Changes $true)
    [void](Get-Changes $false)
    foreach($i in 1,2,3,4,5,0){
        $buttons[$i].RaiseEvent([Windows.RoutedEventArgs]::new([Windows.Controls.Button]::ClickEvent))
        if($script:tab -ne $i){throw 'Navigation did not switch pages'}
    }
    $boxes['live.draft-aggressiveness'].Text='101'
    $blocked=$false
    try{[void](Get-Changes $true)}catch{$blocked=$true}
    if(!$blocked){throw 'Invalid aggressiveness accepted'}
    $boxes['live.draft-aggressiveness'].Text='73'
    $boxes['live.spec'].Text='3'
    $boxes['live.pool-workers'].Text='8'
    $boxes['live.prefill-cpu-share'].Text='0.25'
    $boxes['live.max-running'].Text='2'
    $boxes['live.max-context'].Text='131072'
    $boxes['live.moe-cfg'].Text='4'
    $boxes['live.hc-2cta'].Text='1'
    $boxes['live.mid-db'].Text='3'
    $boxes['live.spec-dynamic-width'].Text='1'
    $boxes['live.expert-predict'].Text='1'
    $boxes['live.prompt-spread'].Text='1'
    $boxes['live.decode-bus-percent'].Text='101'
    $blocked=$false
    try{[void](Get-Changes $true)}catch{$blocked=$true}
    if(!$blocked){throw 'Invalid bus share accepted'}
    $boxes['live.decode-bus-percent'].Text='35'
    $boxes['live.adapt-every'].Text='0'
    $blocked=$false
    try{[void](Get-Changes $true)}catch{$blocked=$true}
    if(!$blocked){throw 'Invalid cadence accepted'}
    $boxes['live.adapt-every'].Text='2'
    $boxes['live.adapt-decay'].Text='0.9'
    $boxes['live.adapt-swaps'].Text='64'
    $boxes['live.decode-cpu-share'].Text='0.3'
    $boxes['live.cum-scale'].Text='1.2'
    $boxes['live.prompt-floor-rows'].Text='2048'
    $boxes['live.floor-bind'].Text='1'
    $boxes['live.expert-profile-save'].Text='D:\prof\live.json'
    $boxes['live.expert-profile-save-every'].Text='5'
    $test=Get-Changes $true | ConvertFrom-Json
    if($test.'expert-predict' -ne 1 -or $test.'spec-dynamic-width' -ne 1 -or $test.'prompt-spread' -ne 1 -or $test.'decode-bus-percent' -ne 35){throw 'Policy controls did not round trip'}
    if($test.'adapt-decay' -ne 0.9 -or $test.'adapt-every' -ne 2 -or $test.'adapt-swaps' -ne 64 -or $test.'decode-cpu-share' -ne 0.3 -or $test.'cum-scale' -ne 1.2 -or $test.'prompt-floor-rows' -ne 2048 -or $test.'floor-bind' -ne 1 -or $test.'expert-profile-save' -ne 'D:\prof\live.json' -or $test.'expert-profile-save-every' -ne 5){throw 'Tier and profile controls did not round trip'}
    if($test.'draft-aggressiveness' -ne 73 -or $test.spec -ne 3 -or $test.'pool-workers' -ne 8 -or $test.'prefill-cpu-share' -ne 0.25 -or $test.'max-running' -ne 2 -or $test.'max-context' -ne 131072 -or $test.'moe-cfg' -ne 4 -or $test.'hc-2cta' -ne 1 -or $test.'mid-db' -ne 3){throw 'Numeric fields did not round trip'}
    $boxes['engine.route-prior'].Text='0.05'
    $boxes['engine.route-tail-skip'].Text='7'
    $test=Get-Changes $false | ConvertFrom-Json
    if($test.engine.'route-prior' -ne 0.05 -or $test.engine.'route-tail-skip' -ne 7 -or $test.models.Count -ne 1){throw 'Startup fields did not round trip'}
    $boxes['engine.kv-block-share'].Children[1].IsChecked=$true
    $test=Get-Changes $false | ConvertFrom-Json
    if($test.engine.'kv-block-share' -ne $true){throw 'KV block share did not round trip on'}
    $boxes['engine.kv-block-share'].Children[0].IsChecked=$true
    $test=Get-Changes $false | ConvertFrom-Json
    if($test.engine.'kv-block-share' -ne $false){throw 'KV block share did not round trip off'}
    $boxes['live.max-running'].Text='999'
    $blocked=$false
    try{[void](Get-Changes $true)}catch{$blocked=$true}
    if(!$blocked){throw "Invalid live limit accepted"}
    Read-Panel
    $probe=$rawMain|ConvertFrom-Json
    $probe.engine|Add-Member -Force -NotePropertyName exp -NotePropertyValue 'other=9,gdn_fold=2'
    Read-Experiments $probe
    if((Read-Field gdn_fold) -ne 2){throw 'GDN check mode was not loaded'}
    if((Read-Field kv_prefetch) -or (Read-Field kv_locality)){throw 'KV experiments must default to off'}
    foreach($k in $experiments){$boxes[$k].Children[1].IsChecked=$true}
    $probe.models[0].kv='int8'
    $blocked=$false
    try{Save-Experiments $probe}catch{$blocked=$true}
    if(!$blocked){throw 'Direct attention accepted incompatible KV'}
    $probe.models[0].kv='nvfp4'
    $boxes['direct_nvfp4'].Children[0].IsChecked=$true
    $blocked=$false
    try{Save-Experiments $probe}catch{$blocked=$true}
    if(!$blocked){throw 'KV prefetch accepted without direct attention'}
    $boxes['direct_nvfp4'].Children[1].IsChecked=$true
    $probe.engine.'route-tail-skip'=7
    $boxes['draft_cost'].Children[0].IsChecked=$true
    Save-Experiments $probe
    if($probe.engine.exp -ne 'other=9,draft_cost=0,expert_cost=1,gdn_fold=1,direct_nvfp4=1,kv_prefetch=1,kv_locality=1,graph_prio_low=1,numa_place=1,tokenizer_parallel=1,attn_f16qk=1,coprune=1,spec_coupled=1,expert_evict=1,park_kv_int8=1,kv_offload=1,dec_bs=1'){throw 'Experiment round trip failed'}
    Read-Experiments $probe
    if(!(Read-Field kv_prefetch) -or !(Read-Field kv_locality)){throw 'KV experiment reload failed'}
    Read-Panel
    Show-Section 0
    $root=$window.Content
    $root.Background='#10151C'
    $root.Margin='0'
    $canvas=[Windows.Controls.Border]::new()
    $canvas.Background='#10151C'
    $canvas.Padding='26,22'
    $window.Content=$null
    $canvas.Resources=$window.Resources
    [Windows.Documents.TextElement]::SetForeground($canvas,[Windows.Media.Brushes]::White)
    [Windows.Documents.TextElement]::SetFontFamily($canvas,[Windows.Media.FontFamily]::new('Segoe UI'))
    $canvas.Child=$root
    $canvas.Measure([Windows.Size]::new(1020,740))
    $canvas.Arrange([Windows.Rect]::new(0,0,1020,740))
    $canvas.UpdateLayout()
    $bmp=[Windows.Media.Imaging.RenderTargetBitmap]::new(1020,740,96,96,[Windows.Media.PixelFormats]::Pbgra32)
    $bmp.Render($canvas)
    $encoder=[Windows.Media.Imaging.PngBitmapEncoder]::new()
    $encoder.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($bmp))
    $f=[IO.File]::Create($Preview)
    try{$encoder.Save($f)}finally{$f.Dispose()}
    "Panel checks OK"
    return
}
$handler=[Net.Http.HttpClientHandler]::new()
$handler.UseProxy=$false
$handler.AllowAutoRedirect=$false
$client=[Net.Http.HttpClient]::new($handler)
$client.Timeout=[TimeSpan]::FromSeconds(2)
$timer=[Windows.Threading.DispatcherTimer]::new()
$timer.Interval=[TimeSpan]::FromSeconds(2)
$script:query=$null
function Update-ServerState {
    if($query -and !$query.IsCompleted){return}
    $label=Find-Control Status
    if($query){
        try{
            $snapshot=$query.GetAwaiter().GetResult()|ConvertFrom-Json
            $e=$snapshot.engine
            if(!$e.model){throw "offline"}
            if(!$e.max_running_live){$label.Text="Online   ·   Live limits unavailable"}
            else{
                $label.Text="Online   ·   $($snapshot.live.slots.active) / $($e.max_running_live) active   ·   $($e.max_context_live) tokens"
                if(!$e.live_file_valid){$label.Text="Online   ·   Invalid live file, keeping previous limits"}
            }
            $label.Foreground='#6DE5C4'
        }catch{$label.Text='Offline or starting';$label.Foreground='#F7CA84'}
    }
    $script:query=$client.GetStringAsync("http://127.0.0.1:$port/metrics")
}
$timer.Add_Tick({Update-ServerState})
Update-ServerState
$timer.Start()
try{[void]$window.ShowDialog()}finally{$timer.Stop();$client.Dispose()}
