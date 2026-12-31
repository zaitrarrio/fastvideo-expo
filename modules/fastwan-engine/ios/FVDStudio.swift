import SwiftUI
import AVKit
import CryptoKit
import Security

private final class DesktopTrust: NSObject, URLSessionTaskDelegate {
    let pin: String
    init(_ pin: String) { self.pin = pin }
    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              let trust = challenge.protectionSpace.serverTrust,
              let chain = SecTrustCopyCertificateChain(trust) as? [SecCertificate],
              let leaf = chain.first,
              SHA256.hash(data: SecCertificateCopyData(leaf) as Data).map({ String(format: "%02x", $0) }).joined() == pin else {
            completionHandler(.cancelAuthenticationChallenge, nil)
            return
        }
        completionHandler(.useCredential, URLCredential(trust: trust))
    }
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

struct FVDModel: Identifiable {
    let id:String
    let title:String
    let phone:Bool
    init(_ id:String,_ title:String,_ phone:Bool = false) {
        self.id=id; self.title=title; self.phone=phone
    }
    var av:Bool { id=="javisdit" || id=="kandinsky-lite" }
    var fixed:Bool { av || id=="ltx-graph" || id=="h3-orbit" }
    var route:String { phone ? "iPhone · Metal" : (id=="ltx-graph" || id=="h3-orbit" ? "Desktop · NVIDIA" : "Desktop · fvd") }
    func frames(_ seconds:Double) -> Int? {
        if fixed || seconds == 0 { return nil }
        if id=="ltx" { return seconds<=0.5 ? 17 : seconds<=1 ? 25 : 49 }
        if id.hasPrefix("fastwan") { return seconds<=0.5 ? 9 : seconds<=1 ? 17 : 33 }
        return seconds<=0.5 ? 9 : seconds<=1 ? 21 : 33
    }
    static let catalog:[FVDModel] = [
        .init("fastwan-int4","FastWan Q4"), .init("fastwan","FastWan FP16"),
        .init("sfwan-int4","Self-Forcing Q4"), .init("sfwan","Self-Forcing FP16"),
        .init("longlive-int4","LongLive Q4"), .init("javisdit","JavisDiT++"),
        .init("kandinsky-lite","Kandinsky Lite"), .init("longlive","LongLive + LoRA"),
        .init("ltx","LTX-2.5 Q4"), .init("ltx-graph","LTX CUDA Graph NVFP4"), .init("h3-orbit","π-H3 · 2 steps")
    ]
}

struct FVDFailure: LocalizedError {
    let errorDescription:String?
    init(_ text:String) { errorDescription=text }
}
struct FVDOutput {
    let url:URL
    var engine:Double?
    var detail:String?
}
enum FVDPeer {
    static func render(_ spec:FVDModel,code:String,prompt:String,length:Double,consent:Bool) async throws -> FVDOutput {
        let model=spec.id
        guard var url = URLComponents(string: code.trimmingCharacters(in: .whitespacesAndNewlines)),
              url.scheme == "https", let host = url.host, url.port != nil,
              url.user == nil, url.password == nil, url.query == nil,
              let pair = url.fragment?.components(separatedBy: "."), pair.count == 2,
              pair[0].count == 64, pair[1].count == 32 else { throw FVDFailure("Paste the entire fvd session link.") }
        let ip = host.split(separator: ".").compactMap { UInt8($0) }
        guard ip.count == 4, ip.map({String($0)}).joined(separator: ".") == host,
              ip[0] == 10 || (ip[0] == 172 && (16...31).contains(ip[1])) || (ip[0] == 192 && ip[1] == 168)
        else { throw FVDFailure("Use a private IPv4 address.") }
        url.path = "/generate"
        url.fragment = nil
        guard let endpoint = url.url else { throw FVDFailure("Invalid address.") }
        var request = URLRequest(url: endpoint, timeoutInterval: 3600)
        request.httpMethod = "POST"
        request.setValue("Bearer " + pair[1], forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        var payload:[String:Any] = ["model":model,"prompt":prompt]
        if let frames=spec.frames(length) { payload["frames"]=frames }
        if spec.av {
            guard consent else { throw FVDFailure("Enable the desktop AV encoder first.") }
            payload["useEncoder"]=true
        }
        request.httpBody=try JSONSerialization.data(withJSONObject:payload)
        let config=URLSessionConfiguration.ephemeral
        config.timeoutIntervalForResource=3600
        let session=URLSession(configuration:config,delegate:DesktopTrust(pair[0]),delegateQueue:nil)
        defer { session.invalidateAndCancel() }
        let (tmp,response)=try await session.download(for:request)
        guard let http=response as? HTTPURLResponse,http.statusCode==200,response.mimeType=="video/mp4" else {
            throw FVDFailure("fvd HTTP \((response as? HTTPURLResponse)?.statusCode ?? 0). Check the desktop version, terminal and installed weights.")
        }
        let target=URL.documentsDirectory.appending(path:model+"-"+UUID().uuidString+".mp4")
        try FileManager.default.moveItem(at:tmp,to:target)
        return FVDOutput(url:target,engine:http.value(forHTTPHeaderField:"X-FVD-Seconds").flatMap(Double.init))
    }
}

enum ClipLimit {
    static func apply(_ url:URL, seconds:Double) async throws -> URL {
        guard seconds>0 else { return url }
        let asset=AVURLAsset(url:url)
        let duration=try await asset.load(.duration).seconds
        guard duration.isFinite, duration+0.04>=seconds else { throw FVDFailure("Source is shorter than requested. Choose Native.") }
        if duration<=seconds {return url}
        let temp=url.deletingLastPathComponent().appending(path:UUID().uuidString+".mp4")
        defer {try? FileManager.default.removeItem(at:temp)}
        guard let export=AVAssetExportSession(asset:asset,presetName:AVAssetExportPresetHighestQuality) else {throw FVDFailure("Export unavailable")}
        export.outputURL=temp
        export.outputFileType = .mp4
        export.timeRange=CMTimeRange(start:.zero,duration:CMTime(seconds:seconds,preferredTimescale:600))
        await export.export()
        guard export.status == .completed else {throw export.error ?? FVDFailure("Could not trim clip")}
        _ = try FileManager.default.replaceItemAt(url,withItemAt:temp)
        return url
    }
}
struct FVDRow: Codable,Identifiable {
    let id:UUID
    let model,route:String
    let pass:Int
    var wait,engine,seconds,fps:Double?
    var width,height:Int?
    var audio:Bool?
    var filename,detail,error:String?
    var sourceSeconds:Double?
    var speed:Double?
    var realtime:Double? { guard let seconds,let wait,wait>0 else{return nil};return seconds/wait }
}
struct FVDSummary: Codable,Identifiable {
    let model,route:String
    let passes,failures:Int
    let medianSeconds,medianSpeed:Double?
    var id:String {model}
}
struct FVDRun: Codable {
    var summaries:[FVDSummary] {
        func median(_ samples:[Double])->Double? {
            guard !samples.isEmpty else {return nil}
            let x=samples.sorted()
            return (x[(x.count-1)/2]+x[x.count/2])/2
        }
        return FVDModel.catalog.compactMap { spec -> FVDSummary? in
            let attempts=rows.filter{$0.model==spec.id}
            guard let first=attempts.first else{return nil}
            let ok=attempts.filter{$0.error==nil}
            return FVDSummary(model:spec.id,route:first.route,passes:ok.count,failures:attempts.count-ok.count,
                 medianSeconds:median(ok.compactMap{$0.wait}),medianSpeed:median(ok.compactMap{$0.realtime}))
        }
    }
    var hardware:String = {
        var system=utsname()
        uname(&system)
        return withUnsafeBytes(of:&system.machine){ String(decoding:$0.prefix(while:{$0 != 0}),as:UTF8.self) }
    }()
    var id=UUID()
    var date=Date()
    var build=Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "dev"
    var os=ProcessInfo.processInfo.operatingSystemVersionString
    var seed=7
    var prompt:String
    var length:Double
    var rows:[FVDRow]=[]
    var file:URL { URL.documentsDirectory.appending(path:"comparison-"+id.uuidString+".json") }
    func save() throws {
        let enc=JSONEncoder()
        enc.outputFormatting=[.prettyPrinted,.sortedKeys]
        var data=try JSONSerialization.jsonObject(with:enc.encode(self)) as? [String:Any] ?? [:]
        data["summary"]=try JSONSerialization.jsonObject(with:enc.encode(summaries))
        data["timing"]="Seconds from preparation to exported file, including delivery. Medians include the first successful pass."
        try JSONSerialization.data(withJSONObject:data,options:[.prettyPrinted,.sortedKeys]).write(to:file,options:.atomic)
    }
}

struct FVDClipView:View {
    let url:URL
    @State private var player:AVPlayer?
    var body:some View {
        VStack {
            VideoPlayer(player:player).aspectRatio(1.5,contentMode:.fit)
            ShareLink(item:url)
        }.onAppear { player=AVPlayer(url:url); player?.play() }.onDisappear { player?.pause() }
    }
}

struct FVDGallery:View {
    @State private var files=[URL]()
    var body:some View {
        List {
            if files.isEmpty { Text("Your generated clips will appear here.") }
            ForEach(files,id:\.self) { url in
                NavigationLink { FVDClipView(url:url) } label:{
                    Label(url.deletingPathExtension().lastPathComponent,systemImage:"play.rectangle")
                        .lineLimit(1).truncationMode(.middle)
                }
            }
        }.navigationTitle("Clips").onAppear {
            let urls=(try? FileManager.default.contentsOfDirectory(at:.documentsDirectory,includingPropertiesForKeys:[.creationDateKey])) ?? []
            files=urls.filter{$0.pathExtension=="mp4"}.sorted {
                ((try? $0.resourceValues(forKeys:[.creationDateKey]).creationDate) ?? .distantPast) >
                ((try? $1.resourceValues(forKeys:[.creationDateKey]).creationDate) ?? .distantPast)
            }
        }
    }
}

struct FVDStudio:View {
    @State private var selected=Set<String>()
    @State private var prompt="A small brass bell swings and rings in a sunlit garden."
    @State private var link=""
    @State private var length=0.0
    @State private var passes=1
    @State private var busy=false
    @State private var stop=false
    @State private var consent=false
    @State private var state=""
    @State private var run:FVDRun?
    @State private var history=[URL]()
    private var picks:[FVDModel] { FVDModel.catalog.filter{selected.contains($0.id)} }
    private var desktop:Bool { picks.contains{!$0.phone} }
    private var usesAV:Bool { picks.contains{$0.av && !$0.phone} }
    var initial:String? = nil
    var body:some View {
        Form {
            if !busy {
                Section("Scene") {
                    TextField("Describe the scene",text:$prompt,axis:.vertical).lineLimit(2...5)
                    Picker("Clip length",selection:$length) {
                        Text("Native").tag(0.0)
                        Text("0.5 s").tag(0.5)
                        Text("1 s").tag(1.0)
                        if !picks.contains(where:{$0.av}) { Text("2 s").tag(2.0) }
                    }
                    if length>0 { Text("Generates complete blocks and trims the export. Fixed models still render their full clip.").font(.caption) }
                    Picker("Passes per model",selection:$passes) {
                        Text("1").tag(1)
                        Text("3").tag(3)
                    }
                }
                Section {
                    Button(selected.count==FVDModel.catalog.count ? "Clear selection" : "Select all") {
                        selected=selected.count==FVDModel.catalog.count ? [] : Set(FVDModel.catalog.map(\.id))
                        length=min(length,1)
                    }
                    ForEach(FVDModel.catalog) { item in
                        Button {
                            if selected.contains(item.id){selected.remove(item.id)}
                            else { selected.insert(item.id); if item.av { length=min(length,1) } }
                        } label:{
                            HStack {
                                VStack(alignment:.leading) {
                                    Text(item.title).foregroundStyle(.primary)
                                    Text(item.route).font(.caption).foregroundStyle(.secondary)
                                }
                                Spacer()
                                Image(systemName:selected.contains(item.id) ? "checkmark.circle.fill" : "circle")
                            }
                        }
                    }
                } header:{ Text("Models · \(selected.count) selected") }
                if desktop {
                    Section("Paired computer") {
                        SecureField("Paste fvd session link",text:$link).textInputAutocapitalization(.never).autocorrectionDisabled()
                        Text("Run fvd serve --host with your private IPv4 address. Prompts for desktop models go to that computer.").font(.caption)
                        if usesAV {
                            Toggle("Allow desktop AV encoder",isOn:$consent)
                            Text("Javis and Kandinsky send text to the computer’s configured encoder. Service charges may apply.").font(.caption)
                        }
                    }
                }
                Section {
                    Button(picks.count*passes>1 ? "Run comparison" : "Generate clip") { Task { await start() } }
                        .disabled(selected.isEmpty || prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty || (desktop && link.isEmpty) || (usesAV && !consent))
                    Text("Seed 7 · Install models first. Every pass saves an MP4. Reports include the prompt.").font(.caption)
                }
            } else {
                ProgressView(value:Double(run?.rows.count ?? 0),total:Double(max(1,picks.count*passes)))
                Button("Stop after current clip") { stop=true }.disabled(stop)
            }
            if !state.isEmpty { Text(state).font(.callout) }
            if let run { results(run) }
            if !busy {
                NavigationLink("Clip gallery") { FVDGallery() }
                if !history.isEmpty {
                    DisclosureGroup("Previous comparisons") {
                        ForEach(history,id:\.self) { file in
                            Button((try? file.resourceValues(forKeys:[.creationDateKey]).creationDate?.formatted()) ?? file.lastPathComponent) {
                                do { run=try JSONDecoder().decode(FVDRun.self,from:Data(contentsOf:file)); state="" }
                                catch {state=error.localizedDescription}
                            }
                        }
                    }
                }
            }
        }.navigationTitle("Generate & compare").navigationBarBackButtonHidden(busy)
        .onAppear { if let initial,selected.isEmpty {selected.insert(initial)}; reload() }
        .interactiveDismissDisabled(busy)
    }
    private func reload() {
        let files=(try? FileManager.default.contentsOfDirectory(at:.documentsDirectory,includingPropertiesForKeys:[.creationDateKey])) ?? []
        history=files.filter{$0.lastPathComponent.hasPrefix("comparison-") && $0.pathExtension=="json"}.sorted{
            ((try? $0.resourceValues(forKeys:[.creationDateKey]).creationDate) ?? .distantPast) >
            ((try? $1.resourceValues(forKeys:[.creationDateKey]).creationDate) ?? .distantPast)
        }
    }
    @ViewBuilder private func results(_ report:FVDRun)->some View {
        Section("Results · \(report.rows.filter{$0.error==nil}.count) completed") {
            Text(report.prompt).lineLimit(3)
            Text("Total includes preparation, rendering, delivery and export. Speed is output seconds per second waited. Compare similar resolutions and routes.").font(.caption)
            ForEach(report.summaries) { metric in
                if let t=metric.medianSeconds,let speed=metric.medianSpeed {
                    LabeledContent(metric.model,value:String(format:"%.2f s · %.3f×",t,speed))
                        .font(.subheadline.monospacedDigit())
                }
            }
            Text("Median of successful passes, including the first.").font(.caption)
            ForEach(report.rows) { row in
                VStack(alignment:.leading,spacing:5) {
                    Text("\(row.model) · Pass \(row.pass)").font(.headline)
                    Text(row.route).font(.caption).foregroundStyle(.secondary)
                    if let err=row.error { Text(err).foregroundStyle(.orange) }
                    else if let wall=row.wait,let seconds=row.seconds,let speed=row.realtime {
                        Text(String(format:"%.2f s total  ·  %.3f×  ·  %.2f s clip",wall,speed,seconds)).monospacedDigit()
                        Text("\(row.width ?? 0)×\(row.height ?? 0) · \(Int((row.fps ?? 0).rounded())) fps · \(row.audio==true ? "AV" : "Silent")").font(.caption)
                        if let engine=row.engine {Text(String(format:"Render %.2f s",engine)).font(.caption)}
                        if let detail=row.detail { ShareLink(item:URL.documentsDirectory.appending(path:detail)){Text("Engine report")} }
                        if let file=row.filename {
                            NavigationLink("Play & share") {FVDClipView(url:URL.documentsDirectory.appending(path:file))}
                        }
                    }
                }
            }
            if !report.rows.isEmpty { ShareLink(item:report.file) { Label("Export JSON",systemImage:"square.and.arrow.up") } }
        }
    }
    @MainActor private func start() async {
        guard !busy else{return}
        busy=true; stop=false
        let old=UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled=true
        defer { busy=false; UIApplication.shared.isIdleTimerDisabled=old; reload() }
        let text=prompt.trimmingCharacters(in:.whitespacesAndNewlines)
        var batch=FVDRun(prompt:text,length:length)
        run=batch
        for pass in 1...passes {
            for item in picks {
                if stop {state="Stopped after \(batch.rows.count) attempts.";return}
                state="\(item.title) · Pass \(pass) of \(passes)"
                var row=FVDRow(id:UUID(),model:item.id,route:item.route,pass:pass)
                let start=ProcessInfo.processInfo.systemUptime
                do {
                    let output=try await generate(item,text)
                    let original=try await AVURLAsset(url:output.url).load(.duration).seconds
                    guard original.isFinite,original>0 else { throw FVDFailure("Invalid media duration") }
                    row.sourceSeconds=original
                    let movie=try await ClipLimit.apply(output.url,seconds:length)
                    row.wait=ProcessInfo.processInfo.systemUptime-start
                    row.engine=output.engine
                    row.detail=output.detail
                    let asset=AVURLAsset(url:movie)
                    guard let video=try await asset.loadTracks(withMediaType:.video).first else {throw FVDFailure("No video track")}
                    let duration=try await asset.load(.duration).seconds
                    guard duration.isFinite,duration>0 else {throw FVDFailure("Invalid duration")}
                    let size=try await video.load(.naturalSize)
                    row.width=Int(size.width); row.height=Int(size.height)
                    row.fps=Double(try await video.load(.nominalFrameRate))
                    row.audio = try await !asset.loadTracks(withMediaType:.audio).isEmpty
                    row.seconds=duration; row.filename=movie.lastPathComponent; row.speed=row.realtime
                } catch {row.error=error.localizedDescription;row.wait=ProcessInfo.processInfo.systemUptime-start}
                batch.rows.append(row)
                run=batch
                do {try batch.save()} catch {state="Could not save report. "+error.localizedDescription;return}
            }
        }
        state="Finished · \(batch.rows.filter{$0.error != nil}.count) failed"
    }
    private func generate(_ item:FVDModel,_ text:String) async throws -> FVDOutput {
        // PHONE
        return try await FVDPeer.render(item,code:link,prompt:text,length:length,consent:consent)
    }
}
