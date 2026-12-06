import * as mg from "../dist/index.js";
import assert from "node:assert/strict";
import test from "node:test";
import OpenAI from "openai";
import { CaptureRuntime } from "../dist/capture.js";
import { setCaptureRuntime, wrap } from "../dist/wrap.js";

function capture(t) {
  const rows=[];
  setCaptureRuntime(new CaptureRuntime({enqueue(row){rows.push(row);return true;}},
    {captureText:false,appRoot:"",skipFrames:[],textMaxBytes:1024}));
  t.after(()=>setCaptureRuntime());
  return rows;
}

test("real Responses client preserves served tier separately from requested tier",async(t)=>{
  const rows=capture(t);
  const client=wrap(new OpenAI({apiKey:"test",maxRetries:0,fetch:async(_url,init)=>{
    assert.equal(JSON.parse(init.body).service_tier,"flex");
    return Response.json({id:"resp_test",object:"response",status:"completed",service_tier:"default",model:"example-model",output:[],usage:{input_tokens:10,output_tokens:2}},{headers:{"x-request-id":"req_test"}});
  }}),"openai");
  const result=await client.responses.create({model:"example-model",input:"Synthetic",service_tier:"flex"}).withResponse();
  assert.equal(result.data.service_tier,"default");
  assert.equal(result.response.headers.get("x-request-id"),"req_test");
  assert.equal(rows.length,1);
  assert.equal(rows[0].service_tier,"default");
  assert.equal(rows[0].requested_service_tier,"flex");
  assert.equal(rows[0].content_opted_in,false);
});

test("a requested tier does not establish the served tier",async(t)=>{
  const rows=capture(t);
  const client=wrap({responses:{create:async()=>({id:"resp_test",status:"completed"})}},"openai");
  await client.responses.create({model:"example-model",input:"Synthetic",service_tier:"flex"});
  assert.equal(rows[0].requested_service_tier,"flex");
  assert.equal(rows[0].service_tier,undefined);
});

for(const [name,path,chunks] of [
  ["chat stream","chat",[{service_tier:"flex",choices:[{delta:{content:"OK"}}]},{choices:[],usage:{prompt_tokens:1,completion_tokens:1}}]],
  ["Responses stream","responses",[{type:"response.created",response:{service_tier:"flex"}},{type:"response.completed",response:{service_tier:"default",status:"completed"}},{type:"response.done"}]],
])test(`${name} retains the latest explicit tier across trailing chunks`,async(t)=>{
  const rows=capture(t);
  const method=async()=>({async *[Symbol.asyncIterator](){yield* chunks;}});
  const client=wrap(path==="chat"?{chat:{completions:{create:method}}}:{responses:{create:method}},"openai");
  const stream=path==="chat"?await client.chat.completions.create({model:"example-model",messages:[],stream:true,service_tier:"flex"}):await client.responses.create({model:"example-model",input:"Synthetic",stream:true,service_tier:"flex"});
  for await(const chunk of stream)assert.ok(chunks.includes(chunk));
  assert.equal(rows.length,1);
  assert.equal(rows[0].service_tier,path==="chat"?"flex":"default");
  assert.equal(rows[0].requested_service_tier,"flex");
});

test("malformed tiers are omitted rather than inferred",async(t)=>{
  const rows=capture(t);
  const client=wrap({chat:{completions:{create:async()=>({service_tier:{unexpected:true},choices:[]})}}},"openai");
  await client.chat.completions.create({model:"example-model",messages:[],service_tier:""});
  assert.equal(rows[0].service_tier,undefined);
  assert.equal(rows[0].requested_service_tier,undefined);
});

const tierCases = [
  ["Anthropic nested usage", "anthropic", "messages.create", {service_tier:"auto"}, {usage:{service_tier:"standard"}}, "standard", "auto"],
  ["Google Vertex Flex", "google", "models.generate_content", {config:{httpOptions:{headers:{"X-Vertex-AI-LLM-Shared-Request-Type":"flex"}}}}, {usageMetadata:{trafficType:"ON_DEMAND_FLEX"}}, "flex", "flex"],
  ["Google standard fallback", "google", "models.generate_content", {config:{serviceTier:"flex"}}, {usageMetadata:{trafficType:"ON_DEMAND"}}, "standard", "flex"],
  ["Google snake case", "google", "models.generate_content", {config:{service_tier:"flex"}}, {usage_metadata:{traffic_type:"ON_DEMAND_FLEX"}}, "flex", "flex"],
  ["Google Developer tier", "google", "models.generate_content", {config:{serviceTier:"flex"}}, {usageMetadata:{serviceTier:"flex"}}, "flex", "flex"],
  ["OpenAI batch transport", "openai", "batch.responses", {batch:true}, {service_tier:"default"}, "batch", undefined],
  ["Anthropic batch transport", "anthropic", "batch.messages", {batch:true}, {usage:{service_tier:"standard"}}, "batch", undefined],
  ["requested batch alone", "anthropic", "messages.create", {service_tier:"batch"}, {}, undefined, "batch"],
];
function finishRow(t,provider,endpoint,request,response,extra={}) {
  const rows=capture(t);
  const runtime=new CaptureRuntime({enqueue(row){rows.push(row);return true;}},{captureText:false,appRoot:"",skipFrames:[],textMaxBytes:1024});
  runtime.finish(runtime.start(provider,endpoint,{model:"example-model",...request}),response,extra);
  return rows[0];
}
for (const [name,provider,endpoint,request,response,served,requested] of tierCases) {
  test(name, (t) => {
    const row=finishRow(t,provider,endpoint,request,response);
    assert.equal(row.service_tier,served);
    assert.equal(row.requested_service_tier,requested);
  });
}
for (const [provider,endpoint,chunks] of [
  ["anthropic","messages.create",[{type:"message_start",message:{usage:{service_tier:"standard"}}},{type:"message_stop"}]],
  ["google","models.generate_content.stream",[{usageMetadata:{trafficType:"ON_DEMAND_FLEX"}},{candidates:[]}]],
]) test(`${provider} stream retains tier before a trailing event`, (t) => {
  const row=finishRow(t,provider,endpoint,{},chunks.at(-1),{stream:true,responseChunks:chunks});
  assert.equal(row.service_tier,provider==="google"?"flex":"standard");
});
test("failed batch results do not establish a served tier", (t) => {
  const row=finishRow(t,"anthropic","batch.messages",{batch:true,service_tier:"batch"},{},{status:"error"});
  assert.equal(row.service_tier,undefined);
});

test("batch adapters do not invent a requested service tier", async (t) => {
  const rows=capture(t);
  const item={custom_id:"tier-regression",result:{type:"succeeded",message:{model:"example-model",usage:{service_tier:"standard"}}}};
  const client=wrap({messages:{batches:{results:async()=>({async *[Symbol.asyncIterator](){yield item;}})}}},"anthropic");
  for await (const value of await client.messages.batches.results("batch-tier-regression")) assert.equal(value,item);
  assert.equal(rows[0].requested_service_tier,undefined);
  assert.equal(rows[0].service_tier,"batch");
});

test("OpenAI batch capture does not invent a requested service tier", async (t) => {
  const rows=capture(t);
  const item={id:"tier-regression",custom_id:"tier-regression",response:{status_code:200,body:{model:"example-model",object:"response",service_tier:"default"}}};
  const text=JSON.stringify(item);
  const client=wrap({files:{content:async()=>({text:async()=>text})}},"openai");
  assert.equal(await (await client.files.content("file-tier-regression")).text(),text);
  assert.equal(rows[0].requested_service_tier,undefined);
  assert.equal(rows[0].service_tier,"batch");
});

test("native Gemini usage includes tool context and thinking in billable token totals",async(t)=>{
  const rows=capture(t);
  const client=wrap({models:{generateContent:async()=>({modelVersion:"example-model",usageMetadata:{promptTokenCount:100,toolUsePromptTokenCount:7,candidatesTokenCount:10,thoughtsTokenCount:5,cachedContentTokenCount:20,trafficType:"ON_DEMAND_FLEX"}})}},"google");
  await client.models.generateContent({model:"example-model",contents:"Synthetic"});
  assert.equal(rows[0].input_tokens,107);
  assert.equal(rows[0].output_tokens,15);
  assert.equal(rows[0].reasoning_tokens,5);
  assert.equal(rows[0].cache_read_tokens,20);
});

mg.init({disabled:true});
test("records a Google batch result once with native thinking, search and tier",t=>{
 const rows=[];
 setCaptureRuntime(new CaptureRuntime({enqueue(row){rows.push(row);return true;}},
 {captureText:true,appRoot:"",skipFrames:[],textMaxBytes:100000}));
 t.after(()=>setCaptureRuntime());
 const item={startedAt:"2026-01-01T00:00:00Z",completedAt:"2026-01-01T00:04:00Z",provider:"google",batchId:"batch-example",customId:"item-example",request:{model:"example-model",contents:[{role:"user",parts:[{text:"Example question"}]}]},
 response:{responseId:"response-example",candidates:[{finishReason:"STOP",content:{role:"model",parts:[{text:"Example answer"}]},groundingMetadata:{webSearchQueries:["example query"]}}],usageMetadata:{promptTokenCount:100,candidatesTokenCount:20,thoughtsTokenCount:7,cachedContentTokenCount:10,trafficType:"ON_DEMAND"}}};
 mg.withContext({tags:{purpose:"example"},sessionId:"session-example"},()=>{
 assert.equal(mg.recordBatchResult(item),true);
 assert.equal(mg.recordBatchResult(item),false);
 });
 assert.equal(rows.length,1);
 assert.equal(rows[0].ts,"2026-01-01T00:00:00.000Z");
 assert.equal(rows[0].latency_ms,240000);
 for(const [key,value] of Object.entries({provider:"google",model:"example-model",service_tier:"batch",input_tokens:100,output_tokens:27,reasoning_tokens:7,cache_read_tokens:10,grounding_queries:1,batch:true,batch_custom_id:"item-example",session_id:"session-example"}))assert.equal(rows[0][key],value,key);
 assert.deepEqual(rows[0].tags,{purpose:"example"});
});
test("records terminal item errors without claiming a successful batch tier",t=>{
 const rows=[];
 setCaptureRuntime(new CaptureRuntime({enqueue(row){rows.push(row);return true;}},
 {captureText:false,appRoot:"",skipFrames:[],textMaxBytes:1024}));
 t.after(()=>setCaptureRuntime());
 for (const provider of ["google","anthropic","openai"]) {
  assert.equal(mg.recordBatchResult({provider,endpoint:provider === "openai" ? "responses" : undefined,batchId:"batch-error",customId:"item",request:{model:"example-model"},error:new Error("Example provider failure")}),true);
 }
 assert.equal(rows.length,3);
 assert.equal(new Set(rows.map(row=>row.request_id)).size,3);
 for (const row of rows) {
  assert.equal(row.error,true);
  assert.equal(row.service_tier,undefined);
 }
});
test("capture faults and unavailable capture do not interrupt result processing",t=>{
 t.after(()=>setCaptureRuntime());
 const item={provider:"google",batchId:"batch-fault",customId:"item",request:{model:"example-model"},response:{usageMetadata:{promptTokenCount:1}}};
 setCaptureRuntime();
 assert.equal(mg.recordBatchResult(item),false);
 setCaptureRuntime({start(){throw new Error("Example telemetry fault");}});
 assert.equal(mg.recordBatchResult(item),false);
 const rows=[];
 setCaptureRuntime(new CaptureRuntime({enqueue(row){rows.push(row);return true;}},
 {captureText:false,appRoot:"",skipFrames:[],textMaxBytes:1024}));
 assert.equal(mg.recordBatchResult(item),true);
 assert.equal(rows.length,1);
});
test("ESM wrapper exports completed batch capture",async()=>{
 const esm=await import("../dist/index.mjs");
 assert.equal(typeof esm.recordBatchResult,"function");
});

test("batch item identity remains stable across worker processes without a response ID", async () => {
  const { spawnSync } = await import("node:child_process");
  const code = `const mg=require('./dist/index.js'); const {CaptureRuntime}=require('./dist/capture.js'); const {setCaptureRuntime}=require('./dist/wrap.js'); mg.init({disabled:true}); setCaptureRuntime(new CaptureRuntime({enqueue(row){process.stdout.write(row.request_id);return true;}},{captureText:false,appRoot:'',skipFrames:[],textMaxBytes:1024})); mg.recordBatchResult({provider:"google",batchId:'batch-restart',customId:'item',request:{model:'example-model'},response:{usageMetadata:{promptTokenCount:1}}});`;
  const run = () => spawnSync(process.execPath, ["-e", code], {cwd: new URL("..", import.meta.url), encoding:"utf8"});
  const first=run(), second=run();
  assert.equal(first.status,0,first.stderr);
  assert.equal(second.status,0,second.stderr);
  assert.match(first.stdout,/^google-batch-[a-f0-9]{64}$/);
  assert.equal(first.stdout,second.stdout);
});
test("completed batch capture rejects malformed runtime inputs without throwing", t => {
  const rows=capture(t);
  for(const item of [null,{}, {provider:"google",batchId:1,customId:"item",request:{model:"example-model"},response:{}}, {provider:"google",batchId:"batch",customId:"item",request:{model:""},response:{}}]) assert.equal(mg.recordBatchResult(item),false);
  assert.equal(rows.length,0);
});
test("completed batch capture fails open when SDK initialization throws",async()=>{
 const {spawnSync}=await import("node:child_process");
 const code=`global.setInterval=()=>{throw new Error('Example initialization fault');}; const mg=require('./dist/index.js'); if(mg.recordBatchResult({provider:"google",batchId:'batch-init',customId:'item',request:{model:'example-model'},response:{}})!==false)process.exit(1);`;
 const result=spawnSync(process.execPath,["-e",code],{cwd:new URL("..",import.meta.url),env:{...process.env,METERGRAPH_APP_TOKEN:"synthetic-token",METERGRAPH_REPOSITORY:"example/repository"},encoding:"utf8"});
 assert.equal(result.status,0,result.stderr);
});
test("invalid or reversed batch timing never reports negative or local observation latency",t=>{
 const rows=capture(t);
 for(const [customId,startedAt,completedAt] of [["invalid","invalid","2026-01-01T00:00:00Z"],["reversed","2026-01-02T00:00:00Z","2026-01-01T00:00:00Z"]]) {
  assert.equal(mg.recordBatchResult({provider:"google",batchId:"batch-timing",customId,startedAt,completedAt,request:{model:"example-model"},response:{usageMetadata:{promptTokenCount:1}}}),true);
 }
 assert.equal(rows.length,2);
 assert.equal(rows[0].latency_ms,undefined);
 assert.equal(rows[1].latency_ms,undefined);
 assert.equal(rows[1].ts,"2026-01-02T00:00:00.000Z");
});

for (const [provider, endpoint, response, input] of [
  ["anthropic", undefined, {id:"msg_manual",type:"message",role:"assistant",model:"example-model",stop_reason:"end_turn",content:[{type:"text",text:"Synthetic answer"}],usage:{input_tokens:100,output_tokens:20,cache_read_input_tokens:10}},100],
  ["openai", "chat.completions", {id:"chatcmpl_manual",object:"chat.completion",model:"example-model",choices:[{finish_reason:"stop",message:{role:"assistant",content:"Synthetic answer"}}],usage:{prompt_tokens:100,completion_tokens:20,prompt_tokens_details:{cached_tokens:10}}},100],
  ["openai", "responses", {id:"resp_manual",object:"response",status:"completed",model:"example-model",output:[{type:"message",role:"assistant",content:[{type:"output_text",text:"Synthetic answer"}]}],usage:{input_tokens:100,output_tokens:20,input_tokens_details:{cached_tokens:10}}},100],
]) test(`explicit ${provider} ${endpoint ?? "messages"} batch capture uses native usage`,t=>{
  const rows=capture(t);
  const item={provider,endpoint,batchId:"shared-example-batch",customId:endpoint??"messages",request:{model:"example-model"},response};
  assert.equal(mg.recordBatchResult(item),true);
  assert.equal(mg.recordBatchResult(item),false);
  assert.equal(rows.length,1);
  assert.equal(rows[0].provider,provider);
  assert.equal(rows[0].endpoint,`batch.${endpoint??"messages"}`);
  assert.equal(rows[0].service_tier,"batch");
  assert.equal(rows[0].batch_id,item.batchId);
  assert.equal(rows[0].batch_custom_id,item.customId);
  assert.equal(rows[0].input_tokens,input);
  assert.equal(rows[0].output_tokens,20);
  assert.equal(rows[0].cache_read_tokens,10);
  assert.equal(rows[0].request_id,response.id);
});
test("manual batch capture rejects unsupported providers and ambiguous OpenAI endpoints",t=>{
 const rows=capture(t);
 const item={batchId:"batch-invalid-provider",customId:"item",request:{model:"example-model"},response:{}};
 for(const options of [{provider:"unknown"},{provider:"openai"},{provider:"openai",endpoint:"files.content"}])assert.equal(mg.recordBatchResult({...item,...options}),false);
 assert.equal(rows.length,0);
});

test("a rejected queue insertion does not acknowledge or deduplicate a batch item",t=>{
 let accepting=false;
 const rows=[];
 setCaptureRuntime(new CaptureRuntime({enqueue(row){if(!accepting)return false;rows.push(row);return true;}},
 {captureText:false,appRoot:"",skipFrames:[],textMaxBytes:1024}));
 t.after(()=>setCaptureRuntime());
 const item={provider:"google",batchId:"queue-retry-example",customId:"item",request:{model:"example-model"},response:{usageMetadata:{promptTokenCount:1}}};
 assert.equal(mg.recordBatchResult(item),false);
 accepting=true;
 assert.equal(mg.recordBatchResult(item),true);
 assert.equal(mg.recordBatchResult(item),false);
 assert.equal(rows.length,1);
});

test("completed custom inference preserves usage and retries rejected enqueue", (t) => {
  mg.init({disabled:true});
  const rows=[]; let accept=false;
  setCaptureRuntime(new CaptureRuntime({enqueue(row){if(accept)rows.push(row);return accept;}},
    {captureText:false,appRoot:"",skipFrames:[],textMaxBytes:1024}));
  t.after(()=>setCaptureRuntime());
  const item={provider:"google",endpoint:"interactions",request:{model:"example-model",service_tier:"deferred"},
    id:"interaction-synthetic",startedAt:"2026-01-01T00:00:00Z",completedAt:"2026-01-01T00:00:02Z",
    response:{id:"interaction-synthetic",status:"completed",service_tier:"deferred",
      usage:{total_input_tokens:10,total_output_tokens:5,total_thought_tokens:2,total_cached_tokens:3},outputs:[]}};
  assert.equal(typeof mg.recordInferenceResult,"function");
  assert.equal(mg.recordInferenceResult({...item,response:{status:"in_progress"}}),false);
  assert.equal(mg.recordInferenceResult(item),false);
  accept=true;
  assert.equal(mg.recordInferenceResult(item),true);
  assert.equal(mg.recordInferenceResult(item),false);
  assert.equal(rows.length,1);
  assert.equal(rows[0].input_tokens,10);
  assert.equal(rows[0].output_tokens,7);
  assert.equal(rows[0].reasoning_tokens,2);
  assert.equal(rows[0].cache_read_tokens,3);
  assert.equal(rows[0].service_tier,"deferred");
  assert.equal(rows[0].latency_ms,2000);
  assert.equal(rows[0].request_json,undefined);
});

for (const status of ["completed","incomplete","requires_action","requires_continuation","failed","cancelled"]) {
  test(`Interactions ${status} preserves explicit usage and Vertex search evidence`, (t)=>{
    const rows=capture(t);
    assert.equal(mg.recordInferenceResult({provider:"vertex-ai",endpoint:"interactions",id:`terminal-${status}`,
      request:{model:"example-model",service_tier:"deferred"},response:{status,
        usage:{total_input_tokens:10},steps:[{type:"google_search_call",arguments:{queries:["Synthetic one","Synthetic two"]}}]}}),true);
    assert.equal(rows[0].input_tokens,10);
    assert.equal(rows[0].output_tokens,undefined);
    assert.equal(rows[0].grounding_queries,2);
    assert.equal(rows[0].service_tier,undefined);
    assert.equal(rows[0].status_code,["failed","cancelled"].includes(status)?"error":"unset");
  });
}

test("completed inference refuses unsupported transports", t=>{
  const rows=capture(t);
  for(const [provider,endpoint] of [["openai","responses"],["example-provider","custom"],["google","poll"]])
    assert.equal(mg.recordInferenceResult({provider,endpoint,id:"unsupported",request:{model:"example-model"},response:{status:"in_progress"}}),false);
  assert.equal(rows.length,0);
});

test("completed inference retains route tags and text privacy", async(t)=>{
  const rows=capture(t);
  await mg.route("synthetic-workload",()=>{
    assert.equal(mg.recordInferenceResult({provider:"google",endpoint:"interactions",id:"context-synthetic",
      request:{model:"example-model",input:"Synthetic private input"},response:{status:"completed",steps:[{type:"model_output",content:[{type:"text",text:"Synthetic output"}]}]}}),true);
  },{tags:{workflow_run_id:"synthetic-run"}});
  assert.equal(rows[0].route,"synthetic-workload");
  assert.equal(rows[0].tags.workflow_run_id,"synthetic-run");
  assert.equal(rows[0].request_json,undefined);
  assert.equal(rows[0].response_text,undefined);
  assert.equal(rows[0].input_tokens,undefined);
  assert.equal(rows[0].grounding_queries,undefined);
});

test("native Interactions counts search executions", (t)=>{
  const rows=capture(t);
  assert.equal(mg.recordInferenceResult({provider:"vertex-ai",endpoint:"interactions",id:"native-authority-synthetic",
    request:{model:"example-model",service_tier:"deferred"},
    response:{status:"completed",usage:{total_input_tokens:10},steps:[
      {id:"search-1",type:"google_search_call",arguments:{queries:["Synthetic query"]}},
      {id:"search-2",type:"google_search_call",arguments:{queries:["Synthetic query"]}},
      {id:"search-1",type:"google_search_call",arguments:{queries:["Synthetic query"]}},
    ]}}),true);
  assert.equal(rows[0].input_tokens,10);
  assert.equal(rows[0].output_tokens,undefined);
  assert.equal(rows[0].grounding_queries,2);
  assert.equal(rows[0].service_tier,undefined);
});

for (const [name,input,expected] of [["tool context",1000,1007],["overflow",Number.MAX_SAFE_INTEGER,undefined]]) {
  test(`Interactions ${name} adds tool prompt tokens safely`, (t)=>{
    const rows=capture(t);
    assert.equal(mg.recordInferenceResult({provider:"vertex-ai",endpoint:"interactions",id:`tool-${name}`,
      request:{model:"example-model"},response:{status:"completed",usage:{total_input_tokens:input,total_tool_use_tokens:7,total_output_tokens:100,total_thought_tokens:50,total_tokens:1157,
        grounding_tool_count:[{type:"google_search",count:2}]}}}),true);
    assert.equal(rows[0].input_tokens,expected);
    assert.equal(rows[0].output_tokens,150);
    assert.equal(rows[0].reasoning_tokens,50);
    assert.equal(rows[0].grounding_queries,null);
  });
}

for (const [name,usage,steps] of [
  ["usage-only search",{total_input_tokens:10,grounding_tool_count:[{type:"google_search",count:2}]},[]],
  ["malformed search",{total_input_tokens:10},[{type:"google_search_call",arguments:{queries:"unknown"}}]],
  ["empty queries with positive count",{grounding_tool_count:[{type:"google_search",count:2}]},[{type:"google_search_call",arguments:{queries:[]}}]],
  ["empty queries with invalid count",{grounding_tool_count:[{type:"google_search",count:"2"}]},[{type:"google_search_call",arguments:{queries:[]}}]],
]) test(`Interactions ${name} keeps search price incomplete`, (t)=>{
  const rows=capture(t);
  assert.equal(mg.recordInferenceResult({provider:"vertex-ai",endpoint:"interactions",id:`unknown-${name}`,request:{model:"example-model"},response:{status:"completed",usage,steps}}),true);
  assert.equal(rows[0].grounding_queries,null);
});

for (const tool of [-1,1.5,"7",Number.MAX_SAFE_INTEGER+1]) test(`invalid tool prompt count ${tool} leaves input unknown`, (t)=>{
  const rows=capture(t);
  assert.equal(mg.recordInferenceResult({provider:"vertex-ai",endpoint:"interactions",id:`invalid-tool-${tool}`,request:{model:"example-model"},response:{status:"completed",usage:{total_input_tokens:10,total_tool_use_tokens:tool}}}),true);
  assert.equal(rows[0].input_tokens,undefined);
});

for (const thought of [-1,1.5,"50",Number.MAX_SAFE_INTEGER+1]) test(`invalid thought count ${thought} leaves output unknown`, (t)=>{
  const rows=capture(t);
  assert.equal(mg.recordInferenceResult({provider:"vertex-ai",endpoint:"interactions",id:`invalid-thought-${thought}`,request:{model:"example-model"},response:{status:"completed",usage:{total_output_tokens:100,total_thought_tokens:thought}}}),true);
  assert.equal(rows[0].output_tokens,undefined);
});

for (const value of [-1,1.5,"3",null,Number.MAX_SAFE_INTEGER+1]) test(`invalid cache counter ${value} leaves input unknown`, (t)=>{
  const rows=capture(t);
  assert.equal(mg.recordInferenceResult({provider:"vertex-ai",endpoint:"interactions",id:`invalid-cache-${value}`,request:{model:"example-model"},response:{status:"completed",usage:{total_input_tokens:10,total_cached_tokens:value}}}),true);
  assert.equal(rows[0].input_tokens,undefined);
});
for (const [name,count] of [["invalid-count",[{type:"google_search",count:"2"}]],["non-array",{}],["negative",[{type:"google_search",count:-1}]]]) test(`invalid grounding ${name} keeps fee unknown`, (t)=>{
  const rows=capture(t);
  assert.equal(mg.recordInferenceResult({provider:"vertex-ai",endpoint:"interactions",id:`invalid-grounding-${name}`,request:{model:"example-model"},response:{status:"completed",usage:{grounding_tool_count:count}}}),true);
  assert.equal(rows[0].grounding_queries,null);
});

test('completed inference dedup belongs to its runtime', t=>{
  const item={provider:'google',endpoint:'interactions',id:'runtime-owned',request:{model:'example-model'},response:{status:'completed'}};
  for(let i=0;i<2;i++) {
    const rows=capture(t);
    assert.equal(mg.recordInferenceResult(item),true);
    assert.equal(mg.recordInferenceResult(item),false);
    assert.equal(rows.length,1);
  }
});
for(const captureText of [false,true]) test(`completed Interactions text after async resume, capture=${captureText}`,async(t)=>{
  const rows=[];
  setCaptureRuntime(new CaptureRuntime({enqueue(row){rows.push(row);return true;}},
    {captureText,appRoot:'',skipFrames:[],textMaxBytes:10000,redact:value=>value.replaceAll('private','redacted')}));
  t.after(()=>setCaptureRuntime());
  await mg.route('async-result',async()=>{
    await Promise.resolve();
    assert.equal(mg.recordInferenceResult({provider:'vertex-ai',endpoint:'interactions',id:`async-text-${captureText}`,
      request:{model:'example-model'},response:{status:'completed',steps:[{type:'model_output',content:[{type:'text',text:'private answer'}]}]}}),true);
  },{tags:{workflow_run_id:'synthetic-run'}});
  assert.equal(rows[0].route,'async-result');
  assert.equal(rows[0].tags.workflow_run_id,'synthetic-run');
  if(captureText) {
    assert.match(JSON.stringify(JSON.parse(rows[0].response_text).content),/redacted answer/);
    assert.doesNotMatch(rows[0].response_text,/private/);
  } else assert.equal(rows[0].response_text,undefined);
});
