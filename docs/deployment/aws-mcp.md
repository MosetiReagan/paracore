# AWS MCP access for Paracore

Checked against official documentation on 2026-12-05. Use the **managed AWS MCP
Server**, part of Agent Toolkit for AWS. AWS identifies it as the successor to
the older AWS API MCP Server. Its authenticated API tools can provision EC2 when
the connected identity has the required AWS permissions. MCP is the access
channel; IAM remains the authorization boundary. See [AWS MCP setup][setup],
[server tools][tools], and [AWS IAM authorization][iam].

## Current connection status

During this implementation, `run auth --json` exposed no AWS connection, and the
agent's declared MCP tools contained no AWS API actions. `uvx` was available;
`aws` was not on this VM's PATH. No AWS login, credential inspection, global MCP
configuration change, IAM change, or cloud provisioning was performed.

The examples below are inert configuration files. Configure the MCP client that
actually supplies tools to the agent, then verify that it exposes authenticated
AWS API tools. Documentation search alone does not establish account access.
This guide does not implement a Paracore EC2 provisioner.

## Browser sign-in: the simplest connection

Use OAuth with the managed server when the MCP client supports it. This option
needs neither local AWS CLI credentials nor a proxy. Have your AWS administrator
prepare a dedicated, limited training identity and allow its AWS Sign-in OAuth
actions, for example through `AWSMCPSignInOAuthAccessPolicy`. That policy enables
sign-in; it does not grant EC2 provisioning permissions. OAuth keeps the existing
IAM and organizational restrictions. Use a training identity rather than an
administrator or root identity. See [AWS OAuth authentication][oauth].

AWS explicitly lists Codex CLI/Desktop in its connection guide. AWS Sign-In also
lists `localhost` and `127.0.0.1` as supported redirects. For a custom MCP client,
verify approved client registration and callback support; use the SigV4 option
below if OAuth registration is unavailable. See [AWS setup][setup] and [AWS
Sign-In client requirements][signin].

For Codex CLI, run these commands on the machine hosting your MCP client:

```bash
codex mcp add aws-mcp --url 'https://aws-mcp.us-east-1.api.aws/mcp?oauth=initialize'
codex mcp login aws-mcp
codex mcp list
```

Complete AWS Sign-in in the browser with the intended account and role. If adding
the server already completes sign-in, a second login is unnecessary. The
endpoint and query parameter are documented by AWS; `add --url`, `login`, and
`list` were also checked using the installed CLI's help and [OpenAI's MCP
guide][codex]. No command above was executed during implementation.

Clients using an `mcpServers` JSON convention can adapt the
[OAuth example](../examples/aws-mcp/managed-oauth.example.json). Codex uses its
own configuration format, so use the CLI command above instead of copying that
JSON into `config.toml`. VS Code uses a `servers` top-level key. The example's
`us-east-1` endpoint is illustrative; choose a supported endpoint and explicitly
select the Region for each provisioning plan. See [AWS setup][setup].

## SigV4 profile and optional tool filtering

Use the official MCP Proxy for AWS if your client needs a local stdio server, an
explicit credential profile, or the proxy's read-only tool filter. Prepare an
IAM Identity Center profile with only the account-inspection permissions needed
for the pilot. On the client machine, use a current AWS CLI v2 and `uvx`:

```bash
aws configure sso --profile paracore-training-readonly
aws sso login --profile paracore-training-readonly
aws sts get-caller-identity --profile paracore-training-readonly --query '{Account:Account,Arn:Arn}' --output json
```

These are operator setup commands, not commands executed by this change. The
profile must exist on the machine running the proxy. Keep its credentials and
token cache outside the repository. See [AWS CLI SSO configuration][sso].

The [SigV4 example](../examples/aws-mcp/managed-sigv4-readonly.example.json) selects
one profile and sets an explicit Region. It pins `AWS_MCP_PROXY_PROFILES` to that
same single profile because this variable overrides `--profile` and
`AWS_PROFILE`; an inherited multi-profile list must not widen the connection.
It uses the current documented CLI package, `mcp-proxy-for-aws-cli`, and
`--read-only`. The flag filters out tools
without a `readOnlyHint=true` annotation; it can therefore hide a generic API
execution tool entirely, including that tool's ability to perform reads. It is
not a substitute for an IAM policy that denies mutations. To inspect account
state through a generic API tool, omit that flag only while keeping a strictly
read-only IAM profile. See the [official proxy reference][proxy].

The `@latest` suffix follows AWS's connection example. Record and pin a tested
proxy release before depending on it for unattended provisioning. Neither
installing this example nor removing a proxy filter grants write permissions.

## Account access versus permission to provision

First verify the connected account and principal using an authenticated identity
lookup, then inspect the intended Region, instance types, subnet and security
group. Discover the actual API tools provided by the MCP host before invoking
them. The managed server's current tools include sandboxed `aws___run_script`;
tool availability still depends on the connection and host. [Tool reference][tools]

For later automatic provisioning, the account administrator should scope a
separate training role to the agreed resources. The following is a permission
review checklist, not a deployable IAM policy:

| Capability | Scope to review |
| --- | --- |
| Inspect capacity and networking | Required EC2 Describe actions in the chosen account and Region |
| Launch and tag workers | `ec2:RunInstances` and `ec2:CreateTags`, approved images, instance types, subnets, security groups and project/run tags |
| Shut down the run | `ec2:TerminateInstances` for this run's tagged instances; explicitly handle retained volumes and checkpoint storage |
| Give workers a runtime identity | `iam:PassRole` only for the approved worker role and EC2 service; no role creation or policy editing |
| Read data and commit checkpoints | Only the selected S3 bucket/prefix and encryption key, where these services are part of the plan |
| Bootstrap and collect results | Only the selected mechanism and training hosts; review remote-command permissions separately |

EC2 authorization can involve several resource types in one launch, not only the
new instance ARN. Have the administrator validate the complete policy against
[EC2 resource and condition support][ec2-iam] and [IAM PassRole guidance][passrole].
Do not grant blanket administrative access to make the first launch succeed.

The managed server supports `aws:ViaAWSMCPService` and `aws:CalledViaAWSMCP` for
policies distinguishing MCP traffic. Old preview actions such as
`aws-mcp:InvokeMcp` and `aws-mcp:CallReadWriteTool` no longer enforce access. Use
current service permissions and condition keys. [IAM reference][iam]

## Inputs required before a launch

Record one concrete plan containing the account, Region/AZ, VPC/subnet/security
group, instance-type allowlist, maximum node count, storage limits, purchase
model, maximum hourly and total spend, and a UTC shutdown deadline. Include the
worker role, dataset/checkpoint location, retention rules, and project/run tags.

Enforce instance counts and storage bounds in the provisioner, use IAM conditions
where supported, and arrange teardown that remains effective if the agent or its
login session exits. An expiry tag alone does not shut down EC2. Include storage
and networking in the cost estimate. AWS Budgets alerts use periodically updated
billing data and must not be treated as an immediate spending cap. See [AWS
Budgets update behavior][budgets].

Keep the coordinator and Gloo peers on the trusted private network described in
[distributed deployment](distributed.md). Gloo peer traffic is unauthenticated
and unencrypted; restrict it to participating hosts. Provisioning access does
not provide network connectivity to the nodes. Start with a bounded one-node
pilot and two-node comparison before expanding the fleet.

## Validation boundary

Both example files were parsed as JSON, their local documentation links were
checked, and the Codex commands were compared with CLI help. The AWS connection,
OAuth handshake, profile authorization, IAM policy and EC2 lifecycle have **not**
been exercised. Those checks require the user's configured connection and an
agreed launch plan. No credentials, account IDs or resource IDs are embedded in
the examples.

[setup]: https://docs.aws.amazon.com/agent-toolkit/latest/userguide/getting-started-aws-mcp-server.html
[oauth]: https://docs.aws.amazon.com/agent-toolkit/latest/userguide/oauth-authentication.html
[signin]: https://docs.aws.amazon.com/signin/latest/userguide/aws-mcp-server.html
[tools]: https://docs.aws.amazon.com/agent-toolkit/latest/userguide/understanding-mcp-server-tools.html
[iam]: https://docs.aws.amazon.com/agent-toolkit/latest/userguide/security_iam_service-with-iam.html
[codex]: https://developers.openai.com/codex/mcp/
[sso]: https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html
[proxy]: https://github.com/aws/mcp-proxy-for-aws
[ec2-iam]: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/iam-policies-for-amazon-ec2.html
[passrole]: https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles_use_passrole.html
[budgets]: https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-best-practices.html
